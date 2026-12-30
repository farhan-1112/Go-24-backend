"""Go-24 Complaint API Audit & Walkthrough Script.

Executes all 13 complaint test cases specified in the audit requirements:
- Good EXIF inside Mysuru
- No EXIF
- GPS outside Mysuru
- Stale EXIF timestamp
- Editing software tag
- Screenshot PNG
- Corrupt file
- Renamed text file (.jpg)
- Oversized file (>10MB)
- Near duplicate (pHash match)
- Pin outside Mysuru (geofence block)
- Daily complaint quota (10 per day)
- IDOR cross-citizen read isolation (404)
"""

import asyncio
import io
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone

# Ensure backend root on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import httpx
import piexif
from dotenv import load_dotenv
from PIL import Image

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
DEFAULT_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def to_deg(value, loc):
    if value < 0:
        loc_value = loc[0]
    else:
        loc_value = loc[1]
    abs_value = abs(value)
    deg = int(abs_value)
    t1 = (abs_value - deg) * 60
    minute = int(t1)
    second = int((t1 - minute) * 60 * 100)
    return ((deg, 1), (minute, 1), (second, 100)), loc_value


def make_test_jpeg(lat=12.2850, lng=76.6350, capture_time=None, software=None, make_camera=True, width=800, height=600):
    img = Image.new("RGB", (width, height), color=(random.randint(50, 200), 100, 150))
    exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}

    if make_camera:
        exif_dict["0th"][piexif.ImageIFD.Make] = b"Samsung"
        exif_dict["0th"][piexif.ImageIFD.Model] = b"Galaxy S22"

    if software:
        exif_dict["0th"][piexif.ImageIFD.Software] = software.encode("utf-8")

    dt = capture_time or datetime.now(timezone.utc)
    dt_str = dt.strftime("%Y:%m:%d %H:%M:%S").encode("utf-8")
    exif_dict["Exif"][piexif.ExifIFD.DateTimeOriginal] = dt_str

    if lat is not None and lng is not None:
        lat_deg, lat_ref = to_deg(lat, ["S", "N"])
        lng_deg, lng_ref = to_deg(lng, ["W", "E"])
        exif_dict["GPS"][piexif.GPSIFD.GPSLatitudeRef] = lat_ref.encode("utf-8")
        exif_dict["GPS"][piexif.GPSIFD.GPSLatitude] = lat_deg
        exif_dict["GPS"][piexif.GPSIFD.GPSLongitudeRef] = lng_ref.encode("utf-8")
        exif_dict["GPS"][piexif.GPSIFD.GPSLongitude] = lng_deg

    exif_bytes = piexif.dump(exif_dict)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif_bytes)
    return buf.getvalue()


async def register_and_login_citizen(client: httpx.AsyncClient, prefix: str):
    rand = f"{int(time.time())}_{random.randint(100, 999)}"
    email = f"{prefix}.{rand}@example.com"
    pwd = f"Pass@{rand}_Secure1!"

    reg_payload = {
        "full_name": f"Citizen {prefix}",
        "email": email,
        "password": pwd,
        "pincode": "570001",
        "address": "100 Chamaraja Double Road, Mysuru",
        "language": "en",
        "consent": True,
    }
    r = await client.post("/api/v1/auth/register", json=reg_payload)
    assert r.status_code == 201, f"Reg failed: {r.text}"

    # Auto-verify directly in Mongo for audit efficiency
    from motor.motor_asyncio import AsyncIOMotorClient
    m = AsyncIOMotorClient(os.getenv("MONGO_URI"))
    db = m[os.getenv("MONGO_DB_AUTH")]
    await db.citizens.update_one({"email": email}, {"$set": {"email_verified": True}})

    login_res = await client.post("/api/v1/auth/login", json={"email": email, "password": pwd})
    assert login_res.status_code == 200, f"Login failed: {login_res.text}"
    token = login_res.json()["access_token"]
    user_id = login_res.json()["user"]["id"]
    return email, token, user_id


async def run_complaint_audit(base_url: str):
    print("=" * 70)
    print("Go-24 Complaint API Audit & Walkthrough")
    print(f"Target Base URL: {base_url}")
    print("=" * 70)

    results = []

    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        # 1. Setup Citizen A
        email_a, token_a, id_a = await register_and_login_citizen(client, "auditor.a")
        email_b, token_b, id_b = await register_and_login_citizen(client, "auditor.b")
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        # Case 1: Good EXIF inside Mysuru
        print("\n[Case 1] Good EXIF photo inside Mysuru...")
        p1 = make_test_jpeg(lat=12.2850, lng=76.6350)
        res1 = await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "12.2850", "lng": "76.6350", "browser_lat": "12.2850", "browser_lng": "76.6350", "browser_accuracy": "10.0", "description": "Good pothole report"},
            files={"photo": ("good.jpg", p1, "image/jpeg")},
            headers=headers_a,
        )
        data1 = res1.json()
        results.append(("1. Good EXIF (Mysuru)", res1.status_code, data1.get("trust_band"), str(data1.get("department")), "OK" if res1.status_code == 201 else res1.text))
        print(f"    Status: {res1.status_code}, Band: {data1.get('trust_band')}, Dept: {data1.get('department')}, Tracking: {data1.get('tracking_id')}")
        tracking_a = data1.get("tracking_id")

        # Case 2: No EXIF
        print("\n[Case 2] No EXIF JPEG...")
        img_no_exif = Image.new("RGB", (600, 600), color=(100, 200, 100))
        b_no_exif = io.BytesIO()
        img_no_exif.save(b_no_exif, format="JPEG")
        p2 = b_no_exif.getvalue()
        res2 = await client.post(
            "/api/v1/complaints",
            data={"category": "garbage", "lat": "12.3000", "lng": "76.6500", "description": "No exif garbage"},
            files={"photo": ("no_exif.jpg", p2, "image/jpeg")},
            headers=headers_a,
        )
        data2 = res2.json()
        results.append(("2. No EXIF", res2.status_code, data2.get("trust_band"), str(data2.get("department")), "OK" if res2.status_code == 201 else res2.text))
        print(f"    Status: {res2.status_code}, Band: {data2.get('trust_band')}, Dept: {data2.get('department')}")

        # Case 3: EXIF GPS Outside Mysuru (Bengaluru GPS)
        print("\n[Case 3] EXIF GPS outside Mysuru (Bengaluru)...")
        p3 = make_test_jpeg(lat=12.9716, lng=77.5946)  # Bengaluru
        res3 = await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "12.2850", "lng": "76.6350", "description": "Fake location check"},
            files={"photo": ("bengaluru_gps.jpg", p3, "image/jpeg")},
            headers=headers_a,
        )
        data3 = res3.json()
        results.append(("3. GPS outside Mysuru", res3.status_code, data3.get("trust_band"), str(data3.get("department")), "OK" if res3.status_code == 201 else res3.text))
        print(f"    Status: {res3.status_code}, Band: {data3.get('trust_band')}, Dept: {data3.get('department')}")

        # Case 4: Old timestamp (>24h ago)
        print("\n[Case 4] Stale EXIF timestamp (3 days ago)...")
        p4 = make_test_jpeg(capture_time=datetime.now(timezone.utc) - timedelta(days=3))
        res4 = await client.post(
            "/api/v1/complaints",
            data={"category": "garbage", "lat": "12.2900", "lng": "76.6400", "description": "Old photo"},
            files={"photo": ("old.jpg", p4, "image/jpeg")},
            headers=headers_a,
        )
        data4 = res4.json()
        results.append(("4. Stale timestamp (>24h)", res4.status_code, data4.get("trust_band"), str(data4.get("department")), "OK" if res4.status_code == 201 else res4.text))
        print(f"    Status: {res4.status_code}, Band: {data4.get('trust_band')}, Dept: {data4.get('department')}")

        # Case 5: Editing software tag
        print("\n[Case 5] Editing software tag (Adobe Photoshop)...")
        p5 = make_test_jpeg(software="Adobe Photoshop 2024")
        res5 = await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "12.3100", "lng": "76.6500", "description": "Edited photo"},
            files={"photo": ("photoshop.jpg", p5, "image/jpeg")},
            headers=headers_a,
        )
        data5 = res5.json()
        results.append(("5. Editing software tag", res5.status_code, data5.get("trust_band"), str(data5.get("department")), "OK" if res5.status_code == 201 else res5.text))
        print(f"    Status: {res5.status_code}, Band: {data5.get('trust_band')}, Dept: {data5.get('department')}")

        # Case 6: Screenshot-sized PNG
        print("\n[Case 6] Screenshot-sized PNG (1080x2400)...")
        img_png = Image.new("RGB", (1080, 2400), color=(80, 90, 100))
        b_png = io.BytesIO()
        img_png.save(b_png, format="PNG")
        p6 = b_png.getvalue()
        res6 = await client.post(
            "/api/v1/complaints",
            data={"category": "garbage", "lat": "12.3200", "lng": "76.6600", "description": "Screenshot test"},
            files={"photo": ("screenshot.png", p6, "image/png")},
            headers=headers_a,
        )
        data6 = res6.json()
        results.append(("6. Screenshot PNG", res6.status_code, data6.get("trust_band"), str(data6.get("department")), "OK" if res6.status_code == 201 else res6.text))
        print(f"    Status: {res6.status_code}, Band: {data6.get('trust_band')}, Dept: {data6.get('department')}")

        # Case 7: Corrupt file
        print("\n[Case 7] Corrupt image payload...")
        p7 = b"GIF89a\x00\x00CORRUPT_BYTES_NOT_VALID_IMAGE\xff\xd8\xff"
        res7 = await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
            files={"photo": ("corrupt.jpg", p7, "image/jpeg")},
            headers=headers_a,
        )
        results.append(("7. Corrupt image", res7.status_code, None, None, res7.json()["error"]["code"]))
        print(f"    Status: {res7.status_code}, Error: {res7.json()['error']['code']}")

        # Case 8: Text file renamed .jpg
        print("\n[Case 8] Text file renamed .jpg...")
        p8 = b"This is plain text pretending to be a civic JPEG evidence photo."
        res8 = await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
            files={"photo": ("text.jpg", p8, "image/jpeg")},
            headers=headers_a,
        )
        results.append(("8. Renamed text file", res8.status_code, None, None, res8.json()["error"]["code"]))
        print(f"    Status: {res8.status_code}, Error: {res8.json()['error']['code']}")

        # Case 9: Oversized file (>10MB)
        print("\n[Case 9] Oversized file (11 MB)...")
        p9 = b"\x00" * (11 * 1024 * 1024)
        res9 = await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
            files={"photo": ("huge.jpg", p9, "image/jpeg")},
            headers=headers_a,
        )
        results.append(("9. Oversized (>10MB)", res9.status_code, None, None, res9.json()["error"]["code"]))
        print(f"    Status: {res9.status_code}, Error: {res9.json()['error']['code']}")

        # Case 10: Near-duplicate photo
        print("\n[Case 10] Near-duplicate photo check...")
        # Create subtle pixel perturbation
        base_img = Image.new("RGB", (600, 600), color=(120, 130, 140))
        buf_orig = io.BytesIO()
        base_img.save(buf_orig, format="JPEG")
        orig_bytes = buf_orig.getvalue()

        # Submit original
        await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "12.2860", "lng": "76.6360", "description": "Duplicate test orig"},
            files={"photo": ("orig.jpg", orig_bytes, "image/jpeg")},
            headers=headers_b,
        )

        # Submit near duplicate by citizen A at same location (1 pixel change)
        dupe_img = base_img.copy()
        dupe_img.putpixel((10, 10), (121, 131, 141))
        buf_dupe = io.BytesIO()
        dupe_img.save(buf_dupe, format="JPEG")
        dupe_bytes = buf_dupe.getvalue()
        res10 = await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "12.2860", "lng": "76.6360", "description": "Near duplicate test"},
            files={"photo": ("dupe.jpg", dupe_bytes, "image/jpeg")},
            headers=headers_a,
        )
        data10 = res10.json()
        results.append(("10. Near-duplicate", res10.status_code, data10.get("trust_band"), str(data10.get("department")), "OK" if res10.status_code == 201 else res10.text))
        print(f"    Status: {res10.status_code}, Band: {data10.get('trust_band')}, Dept: {data10.get('department')}")

        # Case 11: Map pin outside Mysuru geofence
        print("\n[Case 11] Map pin outside Mysuru geofence (lat=13.0, lng=77.5)...")
        res11 = await client.post(
            "/api/v1/complaints",
            data={"category": "pothole", "lat": "13.0000", "lng": "77.5000", "description": "Outside pin"},
            files={"photo": ("outside.jpg", p1, "image/jpeg")},
            headers=headers_a,
        )
        results.append(("11. Pin outside Mysuru", res11.status_code, None, None, res11.json()["error"]["code"]))
        print(f"    Status: {res11.status_code}, Error: {res11.json()['error']['code']}")

        # Case 12: Daily complaint limit (10 complaints/day)
        print("\n[Case 12] Enforcing daily complaint cap...")
        # Citizen A has already submitted several. Let's submit until cap of 10 is reached.
        exceeded = False
        retry_after = None
        for i in range(15):
            r = await client.post(
                "/api/v1/complaints",
                data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
                files={"photo": (f"quota_{i}.jpg", make_test_jpeg(width=500+i, height=500+i), "image/jpeg")},
                headers=headers_a,
            )
            if r.status_code == 429:
                exceeded = True
                retry_after = r.headers.get("retry-after")
                print(f"    [+] Daily cap hit at attempt {i+1} with 429 DAILY_LIMIT_REACHED (Retry-After: {retry_after})")
                results.append(("12. Daily limit (429)", 429, None, None, r.json()["error"]["code"]))
                break
        assert exceeded, "Daily cap was not triggered"

        # Case 13: IDOR Isolation (Citizen B cannot read Citizen A's complaint)
        print(f"\n[Case 13] IDOR check: Citizen B reading Citizen A's complaint {tracking_a}...")
        idor_res = await client.get(f"/api/v1/complaints/{tracking_a}", headers=headers_b)
        results.append(("13. IDOR isolation (404)", idor_res.status_code, None, None, idor_res.json()["error"]["code"]))
        print(f"    Status: {idor_res.status_code}, Error: {idor_res.json()['error']['code']}")
        assert idor_res.status_code == 404

    print("\n" + "=" * 70)
    print("COMPLAINT API AUDIT SUMMARY TABLE:")
    print(f"{'Check / Case':<28} | {'Status':<6} | {'Trust Band':<10} | {'Dept / Details':<22}")
    print("-" * 70)
    for name, st, band, dept, det in results:
        b_str = band or "-"
        d_str = dept if dept and dept != "None" else det
        print(f"{name:<28} | {st:<6} | {b_str:<10} | {d_str:<22}")
    print("=" * 70)


if __name__ == "__main__":
    t_url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BASE_URL
    asyncio.run(run_complaint_audit(t_url))
