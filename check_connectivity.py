import asyncio
import os

from dotenv import load_dotenv

# Load backend/.env explicitly
load_dotenv(".env")

MONGO_URI = os.getenv("MONGO_URI", "")
REDIS_URL = os.getenv("REDIS_URL", "")
BREVO_API_KEY = os.getenv("BREVO_API_KEY", "")


async def test_mongo():
    print("\n--- 1. Testing MongoDB Atlas Connectivity ---")
    if not MONGO_URI:
        print("[FAIL] MONGO_URI is empty.")
        return False
    try:
        from motor.motor_asyncio import AsyncIOMotorClient
        client = AsyncIOMotorClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        res = await client.admin.command("ping")
        print(f"[OK] MongoDB Atlas connected successfully! Ping response: {res}")
        dbs = await client.list_database_names()
        print(f"[OK] Databases visible on cluster: {dbs}")
        client.close()
        return True
    except Exception as exc:
        print(f"[FAIL] MongoDB connection failed: {exc}")
        return False


async def test_redis():
    print("\n--- 2. Testing Redis Cloud Connectivity ---")
    if not REDIS_URL:
        print("[SKIP] REDIS_URL is not set.")
        return True

    clean_redis_url = REDIS_URL.strip()
    if clean_redis_url.startswith("redis-cli -u "):
        clean_redis_url = clean_redis_url.replace("redis-cli -u ", "").strip()
        print(f"[NOTE] Stripped 'redis-cli -u ' prefix for connection test: {clean_redis_url[:30]}...")

    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url(clean_redis_url, socket_connect_timeout=5.0)
        pong = await r.ping()
        print(f"[OK] Redis Cloud connected successfully! Ping response: {pong}")
        await r.aclose()
        return True
    except Exception as exc:
        print(f"[FAIL] Redis connection failed: {exc}")
        return False


async def test_brevo():
    print("\n--- 3. Testing Brevo Transactional Email API ---")
    if not BREVO_API_KEY:
        print("[SKIP] BREVO_API_KEY is not set.")
        return True
    try:
        import httpx
        headers = {"api-key": BREVO_API_KEY, "Accept": "application/json"}
        async with httpx.AsyncClient(timeout=8.0) as client:
            res = await client.get("https://api.brevo.com/v3/account", headers=headers)
            if res.status_code == 200:
                data = res.json()
                company = data.get("companyName", "N/A")
                email = data.get("email", "N/A")
                print(f"[OK] Brevo API Key verified! Account Email: {email}, Organization: {company}")
                return True
            else:
                print(f"[FAIL] Brevo API returned status {res.status_code}: {res.text}")
                return False
    except Exception as exc:
        print(f"[FAIL] Brevo API connection failed: {exc}")
        return False


async def main():
    print("========================================")
    print("Go-24 Environment Connectivity Diagnostic")
    print("========================================")
    m_ok = await test_mongo()
    r_ok = await test_redis()
    b_ok = await test_brevo()

    print("\n========================================")
    print(f"Summary: MongoDB: {'PASS' if m_ok else 'FAIL'} | Redis: {'PASS' if r_ok else 'FAIL'} | Brevo: {'PASS' if b_ok else 'FAIL'}")
    print("========================================")


if __name__ == "__main__":
    asyncio.run(main())

