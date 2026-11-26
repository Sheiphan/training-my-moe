"""Small HTML builders for the inference course's lesson content (used by inference_course_lessons.py)."""
from __future__ import annotations

from html import escape


def sec(title: str, *parts: str) -> str:
    return f'<section class="sec"><h2>{title}</h2>\n' + "\n".join(parts) + "\n</section>"


def p(text: str) -> str:
    return f"<p>{text}</p>"


def ul(items: list[str], ordered: bool = False) -> str:
    tag = "ol" if ordered else "ul"
    return f"<{tag}>" + "".join(f"<li>{i}</li>" for i in items) + f"</{tag}>"


def terms(pairs: list[tuple[str, str]]) -> str:
    return '<dl class="terms">' + "".join(f"<dt>{t}</dt><dd>{d}</dd>" for t, d in pairs) + "</dl>"


def flow(steps: list[tuple[str, str] | str]) -> str:
    out = []
    for i, s in enumerate(steps):
        if i:
            out.append('<span class="arr">&rarr;</span>')
        title, note = (s, "") if isinstance(s, str) else s
        out.append(f'<div class="box">{title}' + (f"<small>{note}</small>" if note else "") + "</div>")
    return '<div class="flow">' + "".join(out) + "</div>"


def callout(text: str, kind: str = "") -> str:
    return f'<div class="callout {kind}">{text}</div>'


def table(headers: list[str], rows: list[list], num: tuple[int, ...] = ()) -> str:
    th = "".join(f'<th class="num">{h}</th>' if i in num else f"<th>{h}</th>" for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f'<td class="num">{c}</td>' if i in num else f"<td>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tablewrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def tag(kind: str) -> str:
    return f'<span class="tag {kind.lower()}">{kind.upper()}</span>'


def measured_note(text: str) -> str:
    return f'<p class="measured-note">{text}</p>'


def widget(name: str, title: str, **attrs: str) -> str:
    extra = "".join(f' data-{k.replace("_", "-")}="{escape(str(v), quote=True)}"' for k, v in attrs.items())
    return f'<div class="widget" data-widget="{name}" data-title="{escape(title, quote=True)}"{extra}></div>'


def wrong(items: list[str]) -> str:
    return '<ol class="wrong">' + "".join(f"<li>{i}</li>" for i in items) + "</ol>"


def raw(html: str) -> str:
    return html
