from urllib.parse import parse_qs

from playwright.sync_api import sync_playwright


def test_htmx_submission():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        page.goto("http://127.0.0.1:8000")

        # Verify that at least one language is available
        language = page.locator("#language")
        assert language.locator("option").count() > 1

        # Select the first available language
        selected_language = language.locator(
            "option"
        ).nth(1).get_attribute("value")

        language.select_option(value=selected_language)

        # Wait for HTMX to populate the model selector
        page.wait_for_function(
            "document.querySelector('#model').options.length > 1"
        )

        model = page.locator("#model")
        model.select_option(index=1)

        # Use an invalid model to avoid running actual TTS synthesis.
        # FastAPI should reject it with HTTP 400.
        page.evaluate("""
            const model = document.querySelector("#model");
            const option = document.createElement("option");
            option.value = "web02-invalid-model";
            option.textContent = "Invalid test model";
            model.appendChild(option);
        """)

        model.select_option(value="web02-invalid-model")

        # Enter text
        page.locator("#prompt").fill("Hello world")

        # Submit and capture the HTMX request
        with page.expect_request(
            lambda request: request.url.endswith("/generate")
        ) as request_info:

            with page.expect_response(
                lambda response: response.url.endswith("/generate")
            ) as response_info:

                page.locator(
                    "button[type='submit']"
                ).click()

        request = request_info.value
        response = response_info.value

        # Verify HTTP request
        assert request.method == "POST"

        assert "application/x-www-form-urlencoded" in (
            request.headers["content-type"]
        )

        # Verify submitted form parameters
        form_data = parse_qs(request.post_data)

        assert form_data["language"] == [selected_language]
        assert form_data["model"] == ["web02-invalid-model"]
        assert form_data["prompt"] == ["Hello world"]

        # Verify FastAPI received and rejected the invalid model
        assert response.status == 400

        browser.close()
