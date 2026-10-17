"""Translate portable conversation items when switching Chat/Responses adapters."""


def response_items(messages: list[dict]) -> list[dict]:
    result = []
    for message in messages:
        item = {key: value for key, value in message.items() if key != "extra"}
        if item.get("object") == "response":
            result.extend(item.get("output", []))
        elif item.get("role") == "tool":
            result.append({"type": "function_call_output", "call_id": item["tool_call_id"], "output": item["content"]})
        elif item.get("tool_calls"):
            if item.get("content"):
                result.append({"role": "assistant", "content": item["content"]})
            result.extend({"type": "function_call", "call_id": call["id"], **call["function"]} for call in item["tool_calls"])
        elif item.get("role") and not item.get("type"):
            content = item.get("content") or ""
            result.append({"role": item["role"], "content": content})
        else:
            result.append(item)
    result = [
        {key: value for key, value in item.items()
         if value is not None and not (key == "status" and item.get("type") in {"reasoning", "function_call"})}
        for item in result
    ]
    for item in result:
        if isinstance(item.get("content"), list):
            item["content"] = [
                {"type": "input_image", "image_url": part["image_url"]["url"],
                 "detail": part["image_url"].get("detail", "auto")}
                if part.get("type") == "image_url" else
                part | {"type": "input_text"} if part.get("type") == "text" else part
                for part in item["content"]
            ]
    return result


def chat_messages(messages: list[dict]) -> list[dict]:
    if all(
        message.get("object") != "response" and not message.get("type")
        and not (isinstance(message.get("content"), list) and any(
            part.get("type") in {"input_text", "output_text", "input_image"} for part in message["content"]
        ))
        for message in messages
    ):
        return [{key: value for key, value in message.items() if key != "extra"} for message in messages]
    result = []
    for item in response_items(messages):
        kind = item.get("type")
        if kind == "reasoning":
            continue
        if kind == "function_call":
            call = {"id": item["call_id"], "type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}}
            if result and result[-1].get("tool_calls"):
                result[-1]["tool_calls"].append(call)
            else:
                result.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind == "function_call_output":
            result.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
        elif item.get("role"):
            content = item.get("content") or ""
            if isinstance(content, list):
                if any(part.get("type") == "input_image" and not part.get("image_url") for part in content):
                    raise ValueError("Chat history requires image URLs; Responses file IDs cannot be converted")
                content = [
                    {"type": "text", "text": part["text"]}
                    if part.get("type") in {"input_text", "output_text"} else
                    {"type": "image_url", "image_url": {"url": part["image_url"], "detail": part.get("detail", "auto")}}
                    if part.get("type") == "input_image" else part
                    for part in content
                ]
            result.append({"role": item["role"], "content": content})
        else:
            raise ValueError(f"Cannot convert Responses item {kind!r} to a Chat message")
    return result
