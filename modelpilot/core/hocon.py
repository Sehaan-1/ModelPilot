from collections import OrderedDict
import json
from typing import Any, List, Optional, Tuple


class ConfigTree(OrderedDict):
    """Lightweight OrderedDict-based HOCON / Triton config tree."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        if args or kwargs:
            data = OrderedDict(*args, **kwargs)
            for k, v in data.items():
                self[k] = self._wrap(v)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, ConfigTree):
            return value
        if isinstance(value, dict):
            return ConfigTree(value)
        if isinstance(value, list):
            return [cls._wrap(item) for item in value]
        return value

    def put(self, key_path: str, value: Any) -> None:
        parts = [p for p in str(key_path).split(".") if p != ""]
        if not parts:
            return
        self._put_parts(self, parts, self._wrap(value))

    @classmethod
    def _put_parts(cls, target: Any, parts: List[str], value: Any) -> None:
        head = parts[0]
        rest = parts[1:]

        if isinstance(target, list):
            idx = int(head)
            while len(target) <= idx:
                target.append(ConfigTree())
            if not rest:
                target[idx] = value
            else:
                next_is_idx = rest[0].isdigit()
                if next_is_idx and not isinstance(target[idx], list):
                    target[idx] = []
                elif not next_is_idx and not isinstance(target[idx], ConfigTree):
                    target[idx] = ConfigTree()
                cls._put_parts(target[idx], rest, value)
            return

        if not rest:
            target[head] = value
            return

        next_is_idx = rest[0].isdigit()
        existing = target.get(head)
        if next_is_idx:
            if not isinstance(existing, list):
                converted = []
                if isinstance(existing, dict):
                    for k_sub, v_sub in existing.items():
                        if str(k_sub).isdigit():
                            idx_sub = int(k_sub)
                            while len(converted) <= idx_sub:
                                converted.append(ConfigTree())
                            converted[idx_sub] = cls._wrap(v_sub)
                existing = converted
                target[head] = existing
        else:
            if not isinstance(existing, ConfigTree):
                existing = ConfigTree()
                target[head] = existing
        cls._put_parts(existing, rest, value)

    def get_list(self, key: str, default: Any = None) -> list:
        val = self.get(key, default)
        if isinstance(val, list):
            return val
        raise TypeError(f"Configuration key '{key}' is not a list")

    def as_plain_ordered_dict(self) -> OrderedDict:
        def _unwrap(v: Any) -> Any:
            if isinstance(v, ConfigTree):
                return OrderedDict((k, _unwrap(val)) for k, val in v.items())
            if isinstance(v, dict):
                return OrderedDict((k, _unwrap(val)) for k, val in v.items())
            if isinstance(v, list):
                return [_unwrap(item) for item in v]
            return v

        return _unwrap(self)


class _HoconParser:
    def __init__(self, text: str):
        self.text = text
        self.n = len(text)
        self.pos = 0

    def _skip_ws_and_comments(self, allow_newlines: bool = True) -> None:
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch in (" ", "\t", "\r") or (allow_newlines and ch == "\n"):
                self.pos += 1
            elif ch == "#":
                while self.pos < self.n and self.text[self.pos] != "\n":
                    self.pos += 1
            elif ch == "/" and self.pos + 1 < self.n and self.text[self.pos + 1] == "/":
                while self.pos < self.n and self.text[self.pos] != "\n":
                    self.pos += 1
            else:
                break

    def _peek(self) -> Optional[str]:
        return self.text[self.pos] if self.pos < self.n else None

    def _read_quoted_string(self, quote_char: str) -> str:
        self.pos += 1  # consume opening quote
        out = []
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch == "\\":
                if self.pos + 1 < self.n:
                    nxt = self.text[self.pos + 1]
                    if nxt == "n":
                        out.append("\n")
                    elif nxt == "t":
                        out.append("\t")
                    elif nxt == "r":
                        out.append("\r")
                    else:
                        out.append(nxt)
                    self.pos += 2
                    continue
            if ch == quote_char:
                self.pos += 1
                break
            out.append(ch)
            self.pos += 1
        return "".join(out)

    def _rest_of_line_has_new_entry(self) -> bool:
        i = self.pos
        in_q = None
        while i < self.n and self.text[i] not in ("\n", "\r"):
            ch = self.text[i]
            if ch == "\\" and i + 1 < self.n:
                i += 2
                continue
            if ch in ('"', "'"):
                if in_q == ch:
                    in_q = None
                elif in_q is None:
                    in_q = ch
            elif in_q is None and ch in ("=", ":", "{"):
                return True
            i += 1
        return False

    def _read_bare_token(self, stop_chars: Tuple[str, ...]) -> str:
        start = self.pos
        # Escaped-quoted value such as \"tensorrt_plan\" from CLI --aux-config
        if self.pos + 1 < self.n and self.text[self.pos] == "\\" and self.text[self.pos + 1] in ('"', "'"):
            q = self.text[self.pos + 1]
            self.pos += 2
            while self.pos < self.n:
                if self.text[self.pos] == "\\" and self.pos + 1 < self.n:
                    nxt = self.text[self.pos + 1]
                    self.pos += 2
                    if nxt == q:
                        break
                    continue
                self.pos += 1
            return self.text[start:self.pos].strip()

        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch == "\\" and self.pos + 1 < self.n:
                self.pos += 2
                continue
            if ch in (" ", "\t") and self._rest_of_line_has_new_entry():
                break
            if ch in stop_chars or ch in ("\n", "\r", "#"):
                break
            if ch == "/" and self.pos + 1 < self.n and self.text[self.pos + 1] == "/":
                break
            self.pos += 1
        return self.text[start:self.pos].strip()

    @staticmethod
    def _coerce_scalar(token: str) -> Any:
        if token == "":
            return ""
        lowered = token.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        if lowered == "null":
            return None
        try:
            if token.startswith(("+", "-")) and len(token) > 1 or token.isdigit():
                return int(token)
        except ValueError:
            pass
        try:
            return float(token)
        except ValueError:
            pass
        return token

    def _read_key(self) -> str:
        self._skip_ws_and_comments()
        ch = self._peek()
        if ch in ('"', "'"):
            return self._read_quoted_string(ch)
        start = self.pos
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch in (":", "=", "{", "[", " ", "\t", "\n", "\r", "}"):
                break
            self.pos += 1
        return self.text[start:self.pos].strip()

    def _parse_list(self) -> list:
        self.pos += 1  # consume '['
        items = []
        while self.pos < self.n:
            self._skip_ws_and_comments()
            ch = self._peek()
            if ch is None or ch == "]":
                if ch == "]":
                    self.pos += 1
                break
            if ch == ",":
                self.pos += 1
                continue
            val = self._parse_value(in_list=True)
            items.append(val)
            self._skip_ws_and_comments()
            if self._peek() == ",":
                self.pos += 1
        return items

    def _parse_object(self, stop_at_brace: bool = True) -> ConfigTree:
        tree = ConfigTree()
        if stop_at_brace and self._peek() == "{":
            self.pos += 1
        while self.pos < self.n:
            self._skip_ws_and_comments()
            ch = self._peek()
            if ch is None:
                break
            if ch == "}":
                if stop_at_brace:
                    self.pos += 1
                break
            if ch == ",":
                self.pos += 1
                continue

            key = self._read_key()
            if not key:
                # Avoid infinite loop on unexpected character
                self.pos += 1
                continue

            self._skip_ws_and_comments(allow_newlines=False)
            sep = self._peek()
            if sep in (":", "="):
                self.pos += 1
                self._skip_ws_and_comments()
                value = self._parse_value(in_list=False)
            elif sep in ("{", "["):
                value = self._parse_value(in_list=False)
            else:
                self._skip_ws_and_comments()
                if self._peek() in ("{", "["):
                    value = self._parse_value(in_list=False)
                else:
                    value = None

            self._assign(tree, key, value)
        return tree

    @staticmethod
    def _assign(tree: ConfigTree, key: str, value: Any) -> None:
        if "." in key:
            tree.put(key, value)
            return
        if key in tree:
            existing = tree[key]
            if isinstance(existing, ConfigTree) and isinstance(value, ConfigTree):
                # In protobuf text / repeated blocks (e.g., input { ... } input { ... }),
                # repeated block keys become a list of ConfigTrees unless merging flat keys.
                # Wait: for Triton pbtxt `input` / `output`, collect into list!
                if key in ("input", "output", "instance_group", "model_warmup"):
                    tree[key] = [existing, value]
                else:
                    for sub_k, sub_v in value.items():
                        existing[sub_k] = sub_v
            elif isinstance(existing, list) and isinstance(value, ConfigTree):
                existing.append(value)
            elif isinstance(existing, list) and isinstance(value, list):
                existing.extend(value)
            else:
                tree[key] = value
        else:
            if key in ("input", "output", "instance_group", "model_warmup") and isinstance(value, ConfigTree):
                tree[key] = [value]
            else:
                tree[key] = value

    def _parse_value(self, in_list: bool = False) -> Any:
        self._skip_ws_and_comments()
        ch = self._peek()
        if ch is None:
            return None
        if ch == "{":
            return self._parse_object(stop_at_brace=True)
        if ch == "[":
            return self._parse_list()
        if ch in ('"', "'"):
            raw = self._read_quoted_string(ch)
            # If the string itself represents a JSON list (e.g. "[1, 2, 4]"), parse if convenient?
            # Keep literal strings intact unless it's a pure bracketed list? No, keep string as-is!
            return raw

        stop_chars = (",", "]", "}") if in_list else (",", "}")
        token = self._read_bare_token(stop_chars)
        return self._coerce_scalar(token)

    def parse(self) -> ConfigTree:
        return self._parse_object(stop_at_brace=False)


class ConfigFactory:
    @staticmethod
    def parse_string(content: str) -> ConfigTree:
        if not content or not str(content).strip():
            return ConfigTree()
        return _HoconParser(str(content)).parse()

    @staticmethod
    def from_dict(dictionary: dict) -> ConfigTree:
        return ConfigTree(dictionary or {})


class HOCONConverter:
    @classmethod
    def to_hocon(cls, config: Any, indent: int = 0) -> str:
        lines = cls._format_tree(config, indent=indent)
        return "\n".join(lines)

    @classmethod
    def _format_scalar(cls, val: Any) -> str:
        if isinstance(val, bool):
            return "true" if val else "false"
        if val is None:
            return "null"
        if isinstance(val, (int, float)):
            return str(val)
        text = str(val)
        if text.startswith('\\"') or text.startswith("\\'"):
            return text
        if text.startswith('"') and text.endswith('"'):
            return text
        if text.startswith("'") and text.endswith("'"):
            return text
        # Quote strings containing spaces or special characters if not already quoted
        if any(c.isspace() for c in text) or text == "":
            return json.dumps(text)
        return text

    @classmethod
    def _format_list(cls, items: list, indent: int) -> List[str]:
        pad = " " * indent
        inner_pad = " " * (indent + 2)
        if not items:
            return ["[]"]
        if all(not isinstance(item, (dict, list)) for item in items):
            rendered = ", ".join(cls._format_scalar(item) for item in items)
            return [f"[{rendered}]"]
        lines = ["["]
        for idx, item in enumerate(items):
            suffix = "," if idx < len(items) - 1 else ""
            if isinstance(item, dict):
                lines.append(f"{inner_pad}{{")
                lines.extend(cls._format_tree(item, indent=indent + 4))
                lines.append(f"{inner_pad}}}{suffix}")
            elif isinstance(item, list):
                sub = cls._format_list(item, indent + 2)
                lines.append(f"{inner_pad}{sub[0]}")
                lines.extend(sub[1:])
                if suffix:
                    lines[-1] += suffix
            else:
                lines.append(f"{inner_pad}{cls._format_scalar(item)}{suffix}")
        lines.append(f"{pad}]")
        return lines

    @classmethod
    def _format_tree(cls, mapping: dict, indent: int = 0) -> List[str]:
        pad = " " * indent
        lines = []
        for k, v in mapping.items():
            if isinstance(v, dict):
                lines.append(f"{pad}{k} {{")
                lines.extend(cls._format_tree(v, indent=indent + 2))
                lines.append(f"{pad}}}")
            elif isinstance(v, list):
                rendered_list = cls._format_list(v, indent=indent)
                if len(rendered_list) == 1:
                    lines.append(f"{pad}{k}: {rendered_list[0]}")
                else:
                    lines.append(f"{pad}{k}: {rendered_list[0]}")
                    lines.extend(rendered_list[1:])
            else:
                lines.append(f"{pad}{k}: {cls._format_scalar(v)}")
        return lines
