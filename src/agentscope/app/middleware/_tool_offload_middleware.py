# -*- coding: utf-8 -*-
"""Middleware that offloads long-running tool calls to background tasks.

When a tool times out, this middleware:

- Lets the underlying asyncio task keep running via
  :class:`BackgroundTaskManager` (the task is **never cancelled**).
- Yields a synthetic placeholder :class:`ToolResponse` so the agent
  loop unblocks immediately.
- On task completion (success *or* unhandled failure), pushes a
  :class:`HintBlock` to the session's inbox via the message bus and
  enqueues a wakeup. From there the result follows the same path as a
  team message: :class:`InboxMiddleware` drains it into context on
  the next reasoning step (same run or a fresh wakeup-driven run),
  and :class:`WakeupDispatcher` ensures an idle session is started by
  some process.
- On cancellation (``asyncio.CancelledError`` — e.g. ``ToolStop``,
  session cancel, shutdown) nothing is delivered and no wakeup is
  enqueued, preserving the existing cancel semantics.

The failure hint contains only the tool name, tool-call id, and a
concise error message — no traceback, tool parameters, or credential
data are written to the inbox.

The middleware no longer keeps its own pending-result store or
retrigger callback — both responsibilities now live in the
bus/wakeup infrastructure, which works correctly across processes.
"""
import asyncio
import json
from copy import deepcopy
from typing import AsyncGenerator, Callable

from .._manager import BackgroundTaskManager
from ...middleware import MiddlewareBase
from ...tool import ToolChunk, ToolResponse
from ...message import (
    DataBlock,
    HintBlock,
    TextBlock,
    ToolResultState,
)
from ...agent import Agent
from ..message_bus import MessageBus, MessageBusKeys
from .._bus_ops import enqueue_run_trigger
from ..._logging import logger


# Sentinel object used to signal end-of-stream in the drain queue.
_QUEUE_SENTINEL = object()


def _make_failure_hint(
    tool_name: str,
    tool_call_id: str,
    exc: BaseException,
    hint_source: str,
) -> HintBlock:
    """Build a failure-notification :class:`HintBlock` for a background tool.

    The hint contains only the tool name, tool-call id, and a concise
    error message derived from the exception type and ``str(exc)``.
    Traceback objects, tool parameters, and any other data that could
    contain credentials are deliberately **not** included — the inbox is
    delivered straight into the LLM context and must not leak secrets.

    Args:
        tool_name (`str`):
            Name of the offloaded tool.
        tool_call_id (`str`):
            The original tool-call id so the agent can correlate the
            notification with its earlier call.
        exc (`BaseException`):
            The unhandled exception raised by the background task.
        hint_source (`str`):
            JSON-encoded source metadata (same shape as the success
            path) so :class:`InboxMiddleware` can label the hint.

    Returns:
        `HintBlock`:
            A text-only hint ready to be pushed to the session inbox.
    """
    # Only surface the exception type name and its message — exactly the
    # same information that a synchronous tool failure would expose via
    # ``Toolkit.call_tool`` (``f"{type(e).__name__}: {e}"``).  No
    # traceback, no ``repr`` of the exception (which may include args
    # carrying parameters), no tool-call input.
    msg = str(exc)
    error_text = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
    return HintBlock(
        hint=(
            f"<system-notification>"
            f"Tool '{tool_name}' running in background "
            f"(id={tool_call_id}) has failed with an error.\n\n"
            f"Error: {error_text}\n\n"
            f"You may retry the tool call or continue with alternative "
            f"actions."
            f"</system-notification>"
        ),
        source=hint_source,
    )


class ToolOffloadMiddleware(MiddlewareBase):  # pylint: disable=abstract-method
    """Middleware that offloads timed-out tool calls to background tasks.

    .. note::
        Tools with ``is_state_injected=True`` receive the live
        ``agent.state`` object. Offloading them could race on shared
        state, so they are always executed synchronously instead.

    Args:
        bg_manager (`BackgroundTaskManager`):
            Application-level background task manager. Used to register
            the running asyncio task so :class:`ToolStop` can target it.
        message_bus (`MessageBus`):
            Application message bus. The completion callback uses it to
            push the result HintBlock to the session's inbox and to
            enqueue a wakeup so an idle session is woken on any process.
        user_id (`str`):
            User id of the current request — included in the wakeup
            payload so the dispatcher can re-invoke ``ChatService.run``.
        agent_id (`str`):
            Agent record id (not the display name) — same purpose as
            ``user_id``.
        timeout_secs (`float`, defaults to ``10.0``):
            Maximum seconds to wait for a tool execution before
            offloading it to the background.
    """

    def __init__(
        self,
        bg_manager: BackgroundTaskManager,
        message_bus: MessageBus,
        user_id: str,
        agent_id: str,
        timeout_secs: float = 10.0,
    ) -> None:
        """Bind dependencies.

        Args:
            bg_manager (`BackgroundTaskManager`):
                Application background task manager.
            message_bus (`MessageBus`):
                Application message bus.
            user_id (`str`):
                User id of the current request.
            agent_id (`str`):
                Agent record id (not the display name).
            timeout_secs (`float`, defaults to ``10.0``):
                Tool execution timeout before offloading to background.
        """
        self._bg_manager = bg_manager
        self._message_bus = message_bus
        self._user_id = user_id
        self._agent_id = agent_id
        self._timeout_secs = timeout_secs

    # ------------------------------------------------------------------
    # Middleware hooks
    # ------------------------------------------------------------------

    async def on_acting(  # type:ignore[override]
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Execute a tool with timeout; offload to background on expiry.

        The inner ``next_handler`` generator is wrapped in an
        :mod:`asyncio` task whose output is fed through a
        :class:`asyncio.Queue`.  Items are consumed with a rolling
        deadline.  If the deadline fires before the tool finishes:

        - The running task is **not** cancelled.
        - It is registered with :attr:`_bg_manager` so that
          :class:`ToolStop` can target it and shutdown can cancel it.
        - A separate watcher coroutine is spawned to await the task's
          completion and then push *one* completion notification
          (success result or a concise failure hint for unhandled
          exceptions) as a :class:`HintBlock` to the session inbox +
          enqueue a wakeup.  On cancellation (``ToolStop``, session
          cancel, shutdown) the watcher returns silently — no inbox
          entry and no wakeup.
        - A synthetic :class:`~agentscope.tool.ToolResponse` notifying
          the agent of the background task id is yielded instead.

        .. note::
            Tools with ``is_state_injected=True`` or ``is_external_tool=True``
            bypass this logic and are always executed synchronously.

        Args:
            agent (`Agent`):
                The executing agent.
            input_kwargs (`dict`):
                Acting input kwargs (contains ``tool_call``).
            next_handler (`Callable[..., AsyncGenerator]`):
                The downstream middleware or ``_acting_impl``.

        Yields:
            `ToolChunk | ToolResponse`:
                Normal results when the tool finishes in time, or a
                synthetic ``ToolResponse`` when offloaded.
        """
        tool_call = input_kwargs["tool_call"]

        # ----------------------------------------------------------------
        # Guard: state-injected tools and external tools are never offloaded.
        # - is_state_injected: the tool receives the live agent.state object;
        #   running it concurrently in a background task could cause race
        #   conditions on agent.state. For now, we fall back to synchronous
        #   execution. Once background tasks can be given an isolated state
        #   snapshot this guard should become a hard RuntimeError instead.
        # - is_external_tool: external tools wait for a human/external system
        #   to push a result back; offloading them makes no sense because the
        #   agent would lose track of the pending confirmation.
        tool = await agent.toolkit.get_tool(tool_call.name)
        if tool is not None and (
            tool.is_state_injected or tool.is_external_tool
        ):
            async for item in next_handler(**input_kwargs):
                yield item
            return

        # ----------------------------------------------------------------
        # Wrap next_handler in a Task, draining output into a Queue
        # ----------------------------------------------------------------
        queue: asyncio.Queue = asyncio.Queue()

        async def _drain_to_queue() -> None:
            """Drain next_handler output into *queue*."""
            try:
                async for item in next_handler(**input_kwargs):
                    await queue.put(item)
            except Exception as exc:  # pylint: disable=broad-except
                await queue.put(exc)
            finally:
                await queue.put(_QUEUE_SENTINEL)

        drain_task: asyncio.Task = asyncio.create_task(_drain_to_queue())

        # ----------------------------------------------------------------
        # Consume items until the deadline or normal completion
        # ----------------------------------------------------------------
        loop = asyncio.get_event_loop()
        deadline = loop.time() + self._timeout_secs
        pre_collected: list = []
        completed = False

        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break

            try:
                item = await asyncio.wait_for(
                    queue.get(),
                    timeout=remaining,
                )
            except asyncio.TimeoutError:
                break

            if item is _QUEUE_SENTINEL:
                completed = True
                break

            if isinstance(item, BaseException):
                drain_task.cancel()
                raise item

            pre_collected.append(item)

            # ToolResponse is always the terminal item from _acting_impl
            if isinstance(item, ToolResponse):
                completed = True
                break

        if completed:
            for item in pre_collected:
                yield item
            drain_task.cancel()
            return

        # ----------------------------------------------------------------
        # Timeout path: spawn deliverer, register drain_task, yield synthetic
        # ----------------------------------------------------------------
        session_id = agent.state.session_id
        tool_name = tool_call.name
        snapshot = list(pre_collected)

        logger.info(
            "Tool '%s' timed out after %.1fs, offloading to background: "
            "session_id=%s, agent_id=%s",
            tool_name,
            self._timeout_secs,
            session_id,
            agent.name,
        )

        async def _deliver_when_done() -> None:
            """Wait for the offloaded tool to finish, then push *one*
            completion notification (success *or* failure) to the
            session inbox and enqueue *one* wakeup.

            Three outcomes:

            - **Cancellation** (e.g. ``ToolStop``, session cancel,
              shutdown) — ``asyncio.CancelledError`` propagates out of
              ``drain_task``; we log and return **without** delivering
              anything or triggering a wakeup.  This preserves the
              existing cancel semantics: the agent is already aware it
              issued a stop.
            - **Unhandled exception** — either ``drain_task`` itself
              raises a non-cancel ``Exception``, or the drain coroutine
              caught one and pushed it into the queue (without ever
              producing a ``ToolResponse``).  We build a concise failure
              :class:`HintBlock` (tool name + call id + error message,
              no traceback / parameters) and deliver it through the
              same inbox + wakeup path as a success.
            - **Success** — ``drain_task`` completes and the queue
              holds a ``ToolResponse`` (or no output).  The existing
              delivery behaviour is preserved unchanged, including
              multimodal content blocks.

            The delivery block at the end is the **only** place that
            calls ``queue_push`` / ``enqueue_run_trigger``, guaranteeing
            that a given background task never delivers or wakes the
            session more than once.
            """
            tool_call_id = tool_call.id

            hint_source = json.dumps(
                {
                    "label": "tool_output",
                    "sublabel": f"{tool_name} · {tool_call_id}",
                },
                ensure_ascii=False,
            )

            # ----------------------------------------------------------
            # 1. Await the drain task, classifying the outcome.
            # ----------------------------------------------------------
            hint: HintBlock
            try:
                await drain_task
            except asyncio.CancelledError:
                # User-initiated stop (ToolStop) / session cancel /
                # shutdown — keep existing semantics: no failure
                # notification, no extra wakeup.
                logger.info(
                    "Background tool '%s' cancelled, skipping delivery: "
                    "session_id=%s",
                    tool_name,
                    session_id,
                )
                return
            except Exception as exc:  # pylint: disable=broad-except
                # drain_task itself raised (rare — _drain_to_queue
                # normally catches Exception and pushes it into the
                # queue, but failures in the finally/queue-put path or
                # BaseException-derived errors other than CancelledError
                # can still surface here).  Deliver a failure hint.
                logger.warning(
                    "Background tool '%s' failed with unhandled exception, "
                    "delivering failure notification: session_id=%s",
                    tool_name,
                    session_id,
                    exc_info=True,
                )
                hint = _make_failure_hint(
                    tool_name,
                    tool_call_id,
                    exc,
                    hint_source,
                )
            else:
                # drain_task completed normally — drain remaining
                # queued items and look for a ToolResponse or an
                # exception object pushed by _drain_to_queue.
                remaining_items: list = []
                queue_exc: BaseException | None = None
                while not queue.empty():
                    try:
                        item = queue.get_nowait()
                        if isinstance(item, BaseException):
                            # _drain_to_queue caught an unhandled
                            # exception from next_handler and pushed
                            # it instead of a ToolResponse.
                            queue_exc = item
                        elif isinstance(item, ToolResponse):
                            remaining_items.append(item)
                            break
                    except asyncio.QueueEmpty:
                        break

                if queue_exc is not None:
                    # Unhandled exception captured from the drain
                    # coroutine — no ToolResponse was produced.  Deliver
                    # a failure notification instead of the misleading
                    # "completed with no output" message.
                    logger.warning(
                        "Background tool '%s' raised an unhandled exception, "
                        "delivering failure notification: session_id=%s",
                        tool_name,
                        session_id,
                    )
                    hint = _make_failure_hint(
                        tool_name,
                        tool_call_id,
                        queue_exc,
                        hint_source,
                    )
                else:
                    all_items = snapshot + remaining_items
                    response: ToolResponse | None = next(
                        (i for i in all_items if isinstance(i, ToolResponse)),
                        None,
                    )

                    if response is None or len(response.content) == 0:
                        hint = HintBlock(
                            hint=(
                                f"<system-notification>"
                                f"Tool '{tool_name}' running in background "
                                f"(id={tool_call_id}) has completed with no "
                                f"output."
                                f"</system-notification>"
                            ),
                            source=hint_source,
                        )

                    else:
                        # Preserve all content blocks (text +
                        # multimodal) from the tool response so nothing
                        # is lost.  This path is unchanged — ERROR /
                        # INTERRUPTED-state ToolResponses produced by
                        # Toolkit.call_tool also flow through here with
                        # their original content intact.
                        content_blocks: list[TextBlock | DataBlock] = (
                            deepcopy(
                                response.content,
                            )
                        )

                        prefix = (
                            f"<system-notification>"
                            f"Tool '{tool_name}' running in background "
                            f"(id={tool_call_id}) has completed.\n\n"
                            f"Result:\n\n"
                        )

                        if isinstance(content_blocks[0], TextBlock):
                            content_blocks[0].text = (
                                prefix + content_blocks[0].text
                            )

                        else:
                            content_blocks.insert(0, TextBlock(text=prefix))

                        suffix = "</system-notification>"

                        if isinstance(content_blocks[-1], TextBlock):
                            content_blocks[-1].text += suffix
                        else:
                            content_blocks.append(
                                TextBlock(text=suffix),
                            )

                        hint = HintBlock(
                            hint=content_blocks,
                            source=hint_source,
                        )

            # ----------------------------------------------------------
            # 2. Single delivery point — at most one inbox push and one
            #    wakeup per background task, regardless of outcome.
            # ----------------------------------------------------------
            logger.info(
                "Background tool '%s' delivering completion notification "
                "to inbox and enqueueing wakeup: session_id=%s",
                tool_name,
                session_id,
            )
            await self._message_bus.queue_push(
                MessageBusKeys.inbox(session_id),
                hint.model_dump(mode="json"),
            )
            await enqueue_run_trigger(
                self._message_bus,
                user_id=self._user_id,
                session_id=session_id,
                agent_id=self._agent_id,
            )

        asyncio.create_task(_deliver_when_done())
        task_id = await self._bg_manager.register_task(
            asyncio_task=drain_task,
            session_id=session_id,
            agent_id=self._agent_id,
            user_id=self._user_id,
            tool_name=tool_name,
        )

        logger.info(
            "Synthetic ToolResponse yielded for offloaded tool '%s': "
            "task_id=%s, session_id=%s, agent_id=%s",
            tool_name,
            task_id,
            session_id,
            agent.name,
        )

        placeholder_text = f"""<system-reminder>Tool '{tool_name}' is \
running in background (id={task_id}) for over {self._timeout_secs}s. \
You will be notified automatically when it finishes, so **DO NOT** poll, \
query, or wait for the result yourself. **DO NOT** call any waiting tool \
such as `bash sleep`. You have exactly two valid options:
1. Continue with other independent tasks and ignore this tool for now; or
2. If there is nothing else to do, simply give a text reply without calling \
any tool, which ends the current reasoning loop — just do nothing and end \
this run.
</system-reminder>"""

        yield ToolChunk(
            content=[TextBlock(text=placeholder_text)],
            state=ToolResultState.SUCCESS,
        )

        yield ToolResponse(
            content=[TextBlock(text=placeholder_text)],
            state=ToolResultState.SUCCESS,
            id=tool_call.id,
        )
