"""Optional real-browser check. Install playwright and use the local Edge browser."""

import argparse
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from playwright.sync_api import expect, sync_playwright

ON = "Lambayı yakar mısın?"
OFF = "Işığı kapat lütfen."
DIM = "Parlaklığı biraz azalt."
UP = "Işığın parlaklığını artır."
COMMANDS = (
    (ON, "lighton", "ON", "60%"),
    (DIM, "lightdim", "ON", "40%"),
    (DIM, "lightdim", "ON", "20%"),
    (DIM, "lightdim", "ON", "10%"),
    (DIM, "lightdim", "ON", "10%"),
    (UP, "lightup", "ON", "30%"),
    (UP, "lightup", "ON", "50%"),
    (UP, "lightup", "ON", "70%"),
    (UP, "lightup", "ON", "90%"),
    (UP, "lightup", "ON", "100%"),
    (UP, "lightup", "ON", "100%"),
    (OFF, "lightoff", "OFF", "100%"),
    (DIM, "lightdim", "OFF", "100%"),
    (ON, "lighton", "ON", "100%"),
)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
URL = "http://127.0.0.1:18501"


@contextmanager
def local_server():
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "app.py"),
         "--server.headless", "true", "--server.address", "127.0.0.1", "--server.port", "18501",
         "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("Streamlit exited before becoming ready.")
            try:
                with urllib.request.urlopen(URL + "/_stcore/health", timeout=1) as response:
                    assert response.read().strip() == b"ok"
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("Streamlit did not become ready.")
        yield
    finally:
        process.terminate()
        process.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path, default=ROOT / "report" / "images")
    images = parser.parse_args().screenshots
    images.mkdir(parents=True, exist_ok=True)
    with local_server(), sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=EDGE, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1550}, device_scale_factor=1)
        page.goto(URL, wait_until="domcontentloaded")
        execute = page.get_by_role("button", name="Execute Command")
        command_input = page.get_by_role("textbox", name="Turkish command")
        values = page.get_by_test_id("stMetricValue")
        execute.click()
        expect(page.get_by_text("Enter a Turkish command first.")).to_be_visible()
        expect(values.nth(0)).to_have_text("OFF")
        expect(values.nth(1)).to_have_text("60%")
        for index, (command, intent, on, brightness) in enumerate(COMMANDS):
            command_input.fill(command)
            execute.click()
            expected_label = f"iot_hue_{intent}"
            expect(page.locator("code").filter(has_text=expected_label)).to_be_visible(timeout=120000)
            expect(values.nth(0)).to_have_text(on)
            expect(values.nth(1)).to_have_text(brightness)
            expect(page.locator('[role="progressbar"]')).to_have_count(5)
            expect(page.get_by_text("Prediction confidence", exact=True)).to_be_visible()
            expect(page.get_by_test_id("stDataFrame")).to_be_visible()
            if index == 12:
                expect(page.get_by_text("Light is off. Turn it on before adjusting brightness.")).to_be_visible()
            print(f"{command} -> {expected_label} -> {on}, {brightness}")
            if index == 0:
                page.screenshot(path=str(images / "control_panel.png"))
            if index == 1:
                page.get_by_text("Command History", exact=True).scroll_into_view_if_needed()
                page.get_by_test_id("stDataFrame").wait_for(timeout=30000)
                page.get_by_text("Turkish Light Control", exact=True).scroll_into_view_if_needed()
                page.screenshot(path=str(images / "control_panel_brightness.png"))
        page.get_by_role("button", name="Reset light").click()
        expect(values.nth(0)).to_have_text("OFF")
        expect(values.nth(1)).to_have_text("60%")
        expect(page.get_by_text("Execute a command to see the model prediction.")).to_be_visible()
        expect(page.get_by_test_id("stDataFrame")).to_be_visible()
        browser.close()
    print(f"Browser checks passed. Screenshots saved to {images}.")


if __name__ == "__main__":
    main()
