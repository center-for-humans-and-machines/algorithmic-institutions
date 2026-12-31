"""What a vLLM server does with a model before it needs a GPU, run in the vLLM
image with the server's own container settings (load_check.slurm.sh): parse
the profile's `vllm serve` arguments with vLLM's own parser, build the model
config (which loads the tokenizer, a repository's own code with
--trust-remote-code), the multimodal processing info, render a chat with a
tool through the tokenizer's chat template (the profile's default chat
template arguments, such as the reasoning effort, included) and parse a
rendered tool call back with the profile's tool parser.

    python3 load_check.py <model> <expected prompt text or ''> -- <vllm serve args...>

Exits 1 on the first failure. Any write to a read-only mount (the weights)
fails loudly here, as it would in the server.
"""

import json
import sys


def main():
    model, want = sys.argv[1], sys.argv[2]
    argv = sys.argv[sys.argv.index("--") + 1:]
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args(["--model", model, *argv])
    engine_args = AsyncEngineArgs.from_cli_args(args)
    model_config = engine_args.create_model_config()
    print("model config:", model_config.architectures, "max_model_len",
          model_config.max_model_len, flush=True)

    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.tokenizers.registry import cached_tokenizer_from_config

    if model_config.is_multimodal_model:
        MULTIMODAL_REGISTRY.get_processing_info(model_config)
        print("multimodal processing info: ok", flush=True)
    tokenizer = cached_tokenizer_from_config(model_config)
    print("tokenizer:", type(tokenizer).__name__, flush=True)

    tools = [{"type": "function", "function": {
        "name": "write_file", "description": "Write a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}}]
    kwargs = dict(args.default_chat_template_kwargs or {})
    mistral = args.tokenizer_mode == "mistral"
    effort = kwargs.pop("reasoning_effort", None)
    if effort is not None and mistral:
        # mistral-common takes the request's reasoning_effort itself, as the
        # server passes it (no chat template)
        kwargs["reasoning_effort"] = effort
    elif effort is not None:
        kwargs.setdefault("thinking_effort", effort)
    messages = [{"role": "user", "content": "Write hello to a.txt."}]
    ids = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                                        add_generation_prompt=True, **kwargs)
    prompt = tokenizer.decode(ids)
    print(f"rendered prompt: {len(ids)} tokens", flush=True)
    if want and want not in prompt:
        print(f"FATAL: the rendered prompt lacks {want!r}:\n{prompt[:2000]}")
        return 1
    print(f"the prompt has {want!r}" if want else "no prompt text expected")

    if args.tool_call_parser:
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )
        from vllm.tool_parsers import ToolParserManager

        call = {"id": "call_0", "type": "function", "function": {
            "name": "write_file",
            "arguments": json.dumps({"path": "a.txt", "content": "hello"})}}
        before = tokenizer.decode(tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, **kwargs))
        # mistral-common renders no chat that ends with the assistant: the
        # tool's result follows, and the call is what precedes the end of
        # the assistant's turn
        result_turn = [{"role": "tool", "tool_call_id": "call_0",
                        "name": "write_file", "content": "ok"}] if mistral else []
        after = tokenizer.decode(tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": "",
                         "reasoning_content": "", "tool_calls": [call]}] + result_turn,
            tools=tools, tokenize=True, **kwargs))
        output = after[len(before):] if after.startswith(before) else after
        if mistral:
            output = output.split("</s>")[0]
        parser_cls = ToolParserManager.get_tool_parser(args.tool_call_parser)
        request = ChatCompletionRequest(model=model, messages=messages, tools=tools)
        tool_parser = parser_cls(tokenizer)
        result = tool_parser.extract_tool_calls(output, request)
        names = [c.function.name for c in result.tool_calls]
        parsed = [json.loads(c.function.arguments) for c in result.tool_calls]
        print("tool parser", args.tool_call_parser, "on the rendered call:",
              result.tools_called, names, parsed)
        if names != ["write_file"] or parsed != [{"path": "a.txt", "content": "hello"}]:
            print(f"FATAL: the tool call did not parse back; model output:\n{output!r}")
            return 1
    print("LOAD CHECK OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
