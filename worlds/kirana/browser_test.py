"""Optional end-to-end checks and deterministic 5x replay capture."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

frames = Path('.cache/kirana-tea')
frames.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True)
    page = browser.new_page(viewport=dict(width=1440, height=860))
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(Path('results/kirana/index.html').resolve().as_uri()+'?film')
    assert not errors, errors
    page.fill('#finder', 'Assam tea')
    page.evaluate('document.activeElement.blur()')
    assert 'B5' in page.inner_text('#loc')
    page.screenshot(path='.cache/kirana.png')
    if 'film' in sys.argv:
        for i in range(195):
            page.evaluate('t=>window.replay.seek(t)', 685+i/3)
            if i == 21:
                page.click('#send')
            page.screenshot(type='jpeg', quality=92, path=frames/f'{i:04}.jpg')
        assert '35 seconds' in page.inner_text('#notice')
    else:
        page.click('#b3')
        page.click('#send')
        page.click('#burst')
        page.click('#end')
        assert page.inner_text('#done') == '331'
        page.click('#start')
        page.click('#skip')
        assert page.inner_text('#timer') == '09:30'
        for policy in ['fixed','light','frequency','pairs','dispatch','guarded']:
            page.select_option('#policy',policy)
            page.select_option('#mix','1')
            page.click('#end')
            assert page.inner_text('#done')=='320'
        page.click('#seed')
        page.set_viewport_size(dict(width=390,height=844))
        page.screenshot(path='.cache/mobile.png',full_page=True)
        assert page.evaluate('document.body.scrollWidth') <= 390
        page.goto(Path('results/kirana/index.html').resolve().as_uri())
        page.click('#play')
        page.select_option('#speed','20')
        page.click('#play')
        page.wait_for_function('replay.shop.time>691')
    assert not errors, errors
    browser.close()
