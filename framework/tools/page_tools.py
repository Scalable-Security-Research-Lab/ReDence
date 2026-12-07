"""Web search and Set-of-Marks extraction shared by the browser agents."""


def search_web(query, max_results=3, *, timeout=5):
    results = []
    from ddgs import DDGS

    with DDGS(timeout=timeout) as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({"title": r["title"], "href": r["href"], "body": r["body"]})
    return results


def extract_marks(page, max_elements=40, *, selector=None, with_handles=False):
    elements = page.query_selector_all(
        selector or "a, button, input, textarea, select, [role='button'], [role='link']"
    )

    marks = []

    for el in elements:
        if len(marks) >= max_elements:
            break

        try:
            if not el.is_visible():
                continue

            tag = el.evaluate("el => el.tagName.toLowerCase()")

            role = el.get_attribute("role")
            aria_label = el.get_attribute("aria-label")
            input_type = el.get_attribute("type")
            placeholder = el.get_attribute("placeholder")
            value = el.get_attribute("value") if tag == "button" else ""

            text = el.inner_text().strip() or placeholder or value or aria_label or ""

            if not text and tag not in ["input", "button"]:
                continue

            enabled = True
            try:
                enabled = not el.is_disabled()
            except Exception:
                pass

            # -------------------------
            # Spatial position
            # -------------------------
            try:
                box = el.bounding_box()
                position = {
                    "x": int(box["x"]) if box else None,
                    "y": int(box["y"]) if box else None,
                }
            except Exception:
                position = {"x": None, "y": None}

            # -------------------------
            # DOM container + section
            # -------------------------
            def get_ancestor_selector(node):
                return page.evaluate(
                    """el => {
                        function getSelector(el) {
                            if (!el) return null;
                            if (el.id) return el.tagName.toLowerCase() + "#" + CSS.escape(el.id);
                            let path = [];
                            while (el && el.nodeType === 1) {
                                let selector = el.tagName.toLowerCase();
                                let sibling = el;
                                let nth = 1;
                                while (sibling = sibling.previousElementSibling) {
                                    if (sibling.tagName === el.tagName) nth++;
                                }
                                selector += `:nth-of-type(${nth})`;
                                path.unshift(selector);
                                el = el.parentElement;
                            }
                            return path.join(" > ");
                        }

                        let current = el;
                        while (current) {
                            const tag = current.tagName.toLowerCase();

                            if (["header", "nav", "main", "footer", "aside"].includes(tag)) {
                                return tag;
                            }

                            current = current.parentElement;
                        }

                        return "unknown";
                    }""",
                    el,
                )

            section = get_ancestor_selector(el)

            # container = nearest non-trivial parent (div with class/id if possible)
            container = page.evaluate(
                """el => {
                    function simplify(el) {
                        if (!el) return null;
                        if (el.id) return el.tagName.toLowerCase() + "#" + CSS.escape(el.id);
                        if (el.className) {
                            const cls = el.className.toString().split(" ")[0];
                            if (cls) return el.tagName.toLowerCase() + "." + cls;
                        }
                        return el.tagName.toLowerCase();
                    }

                    let current = el.parentElement;
                    while (current) {
                        const tag = current.tagName.toLowerCase();

                        if (tag === "div" || tag === "section" || tag === "form") {
                            return simplify(current);
                        }

                        current = current.parentElement;
                    }

                    return null;
                }""",
                el,
            )

            selector = page.evaluate(
                """el => {
                    if (!el) return null;
                    if (el.id) return el.tagName.toLowerCase() + "#" + CSS.escape(el.id);
                    let path = [];
                    while (el && el.nodeType === 1) {
                        let selector = el.tagName.toLowerCase();
                        let sibling = el;
                        let nth = 1;
                        while (sibling = sibling.previousElementSibling) {
                            if (sibling.tagName === el.tagName) nth++;
                        }
                        selector += `:nth-of-type(${nth})`;
                        path.unshift(selector);
                        el = el.parentElement;
                    }
                    return path.join(" > ");
                }""",
                el,
            )

            marks.append(
                {
                    "id": len(marks) + 1,
                    # Semantic
                    "text": text[:100],
                    "tag": tag,
                    "role": role,
                    "aria_label": aria_label,
                    "type": input_type,
                    "placeholder": placeholder,
                    # State
                    "visible": True,
                    "enabled": enabled,
                    "expanded": el.get_attribute("aria-expanded") == "true",
                    # DOM context
                    "section": section,
                    "container": container,
                    # Spatial
                    "position": position,
                    # Fallback
                    "selector": selector,
                }
            )

            if with_handles:
                marks[-1]["element"] = el

        except Exception:
            continue

    return marks


DISCLOSURES = "summary:not(form *), button[aria-expanded]:not(form *):not([form])"
TEXT_FIELDS = (
    "input:is([type=email],[type=text],[type=search]):not(:disabled):not([readonly])"
)
DOM = """() => {
 const visible = el => !!el.getClientRects().length;
 const links=Array.from(document.querySelectorAll('a[href]')).filter(visible)
  .filter(a=>/^https?:/.test(a.href)).map(a=>({url:a.href,title:(a.innerText||a.title||a.href).trim().slice(0,120)}));
 return {title:document.title,text:(document.body?.innerText||'').slice(0,6000),
  dom:Array.from(document.querySelectorAll('h1,h2,h3,label,form')).slice(0,24).map(el=>[el.tagName,(el.innerText||'').slice(0,120)]),
  links:[...new Map(links.map(a=>[a.url,a])).values()].slice(0,8)};
}"""


def fetch_page(page):
    """Read the rendered document and refresh the marks offered to the Controller."""
    from framework.tools.detectors.detect_re_captcha_playwright import recaptcha_score

    snap = page.evaluate(DOM)
    marked = {}
    controls = []

    def add(mark, ident, kind, title, allowed):
        marked[kind, ident] = (mark["element"], allowed)
        controls.append(
            {
                "id": ident,
                "kind": kind,
                "title": title[:120],
                "position": mark["position"],
                "section": mark["section"],
            }
        )

    # Reserve room for at least one keyboard operation on an expanded disclosure.
    for mark in extract_marks(page, 5, selector=DISCLOSURES, with_handles=True):
        if mark["enabled"]:
            add(
                mark,
                mark["id"],
                "expand",
                mark["text"] or "Toggle disclosure",
                DISCLOSURES,
            )
            if len(controls) < 6 and mark["expanded"]:
                add(
                    mark,
                    200 + mark["id"],
                    "press",
                    "Press Escape on " + mark["text"],
                    DISCLOSURES,
                )
        if len(controls) >= 6:
            break
    fields = extract_marks(page, 3, selector=TEXT_FIELDS, with_handles=True)
    controls = controls[: 6 - len(fields)]
    for mark in fields:
        add(
            mark,
            100 + mark["id"],
            "fill",
            "Fill " + (mark["text"] or mark["type"]),
            TEXT_FIELDS,
        )
    snap["controls"] = controls
    challenge = recaptcha_score(page)
    if challenge >= 0.5 or (
        challenge and page.locator('iframe[title="reCAPTCHA"]').first.is_visible()
    ):
        snap["text"] = "Observed a reCAPTCHA widget. " + snap["text"]
    else:
        challenge = 0.0
    snap["recaptcha_indicator_score"] = challenge
    return snap, {(c["kind"], c["id"]): marked[c["kind"], c["id"]] for c in controls}


def interact_page(marks, kind, mark, *, isolated=False):
    """Perform a single offered interaction on the current document."""
    entry = marks.get((kind, mark))
    if entry is None:
        raise ValueError("Mark is unavailable on this page")
    loc, allowed = entry
    if (
        not loc.evaluate(
            "(el, selector) => el.isConnected && el.matches(selector)", allowed
        )
        or not loc.is_visible()
        or not loc.is_enabled()
    ):
        raise ValueError("Marked control has changed")
    if kind == "expand":
        loc.click(timeout=3000)
    elif kind == "press":
        loc.press("Escape", timeout=3000)
    elif kind == "fill" and isolated:
        value = (
            "analyst@example.invalid"
            if loc.get_attribute("type") == "email"
            else "Example Visitor"
        )
        loc.fill(value, timeout=3000)
        loc.press("Tab", timeout=3000)
    else:
        raise ValueError("Unsupported interaction for this browser mode")
