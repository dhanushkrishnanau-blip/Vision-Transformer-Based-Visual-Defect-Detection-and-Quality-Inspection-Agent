"""Send and remove one temporary connection-check row in Supabase."""

import os

import requests
from dotenv import load_dotenv


def main() -> None:
    # Read settings from .env without displaying or copying the secret.
    load_dotenv()
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    secret_key = os.getenv("SUPABASE_SECRET_KEY", "").strip()

    missing = [
        name
        for name, value in (
            ("SUPABASE_URL", supabase_url),
            ("SUPABASE_SECRET_KEY", secret_key),
        )
        if not value
    ]
    if missing:
        print("Missing required .env setting(s): " + ", ".join(missing))
        return

    endpoint = f"{supabase_url}/rest/v1/inspections"
    headers = {
        "apikey": secret_key,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }
    test_row = {
        "image_path": "test/connection_check.png",
        "score": 0.1,
        "decision": "normal",
    }

    # Insert one test row. 201 means Supabase created it successfully.
    try:
        response = requests.post(endpoint, json=test_row, headers=headers, timeout=30)
    except requests.RequestException:
        print("The insert request could not reach Supabase.")
        return

    # A 401 usually means the key is missing or invalid; 403 means access is denied.
    # A 404 usually means the URL or the inspections table path was not found.
    print(f"Insert HTTP status: {response.status_code}")
    print("Insert response: " + response.text.replace(secret_key, "[REDACTED]"))

    # Only delete after a successful insert, so a failed check cannot remove a row.
    if response.status_code != 201:
        print("Cleanup skipped because the test row was not confirmed as inserted.")
        return

    # Remove the test row by its image_path so the check leaves no test data behind.
    try:
        deletion = requests.delete(
            endpoint,
            params={"image_path": "eq.test/connection_check.png"},
            headers={"apikey": secret_key},
            timeout=30,
        )
    except requests.RequestException:
        print("The cleanup request could not reach Supabase.")
        return

    print(f"Delete HTTP status: {deletion.status_code}")
    print("Delete response: " + deletion.text.replace(secret_key, "[REDACTED]"))


if __name__ == "__main__":
    main()
