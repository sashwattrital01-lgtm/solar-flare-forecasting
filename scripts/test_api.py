#!/usr/bin/env python3
"""Test script to verify Helioviewer API and NOAA GOES data access."""

import urllib.request
import urllib.parse
import json
import os

# Test Helioviewer API
def test_helioviewer():
    print("Testing Helioviewer API...")

    # Build the URL - need to URL-encode brackets
    base_url = "https://api.helioviewer.org/v2/takeScreenshot/"
    params = {
        "date": "2024-05-10T12:00:00.000Z",
        "imageScale": 4.0,
        "layers": "[SDO,AIA,AIA,193,1,100]",  # Will be encoded
        "events": "",
        "eventLabels": "false",
        "scale": "false",
        "watermark": "false",
        "x1": -1000,
        "y1": -1000,
        "x2": 1000,
        "y2": 1000,
        "width": 512,
        "height": 512,
        "display": "true"
    }

    # URL encode the parameters
    encoded_params = urllib.parse.urlencode(params, safe='[]')
    url = f"{base_url}?{encoded_params}"
    print(f"URL: {url[:100]}...")

    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as response:
            data = response.read()
            print(f"Success! Got {len(data)} bytes")
            with open("test_screenshot.png", "wb") as f:
                f.write(data)
            print("Saved to test_screenshot.png")
            return True
    except Exception as e:
        print(f"Error: {e}")
        return False

# Test NOAA GOES API
def test_noaa_goes():
    print("\nTesting NOAA GOES API...")

    url = "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json"

    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode('utf-8'))
            print(f"Success! Got {len(data)} records")
            if data:
                print(f"Sample record keys: {list(data[0].keys())}")
            return True
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    os.chdir(r"C:\Users\Sashwattrital\Documents\Default Project\IMIS-Portfolio\solar-flare-forecasting")
    test_helioviewer()
    test_noaa_goes()