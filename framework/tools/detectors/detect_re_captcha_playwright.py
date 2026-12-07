"""Observe reCAPTCHA indicators in the current page."""

from playwright.sync_api import Error, Page


def recaptcha_score(page: Page, timeout_ms=500) -> float:
    score = 0.0

    recaptcha_iframe = page.locator('iframe[title="reCAPTCHA"]').first
    if recaptcha_iframe.count() > 0 and recaptcha_iframe.is_visible(timeout=timeout_ms):
        score += 0.25

    site_key = page.locator("[data-sitekey]").first
    if site_key.count() > 0 and site_key.is_visible(timeout=timeout_ms):
        score += 0.5

    try:
        js_obj = page.evaluate("() => typeof window.grecaptcha !== 'undefined'")
        if js_obj:
            score += 0.25
    except Error:
        # Keep detector non-fatal if script execution is blocked.
        pass

    return score
