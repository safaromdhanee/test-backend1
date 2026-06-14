from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import settings


class Mongo:
    client: AsyncIOMotorClient | None = None
    db: AsyncIOMotorDatabase | None = None


mongo = Mongo()


async def connect() -> None:
    mongo.client = AsyncIOMotorClient(settings.mongodb_uri)   # was: mongo_uri
    mongo.db = mongo.client[settings.mongodb_db]              # was: mongo_db
    await mongo.client.admin.command("ping")
    await ensure_indexes()
    users_count = await mongo.db[settings.mongo_collection_users].count_documents({})
    print(
        f"[MongoDB] Connected — database={settings.mongodb_db!r}, "
        f"users_collection={settings.mongo_collection_users!r}, "
        f"existing_users={users_count}"
    )


async def ensure_indexes() -> None:
    if mongo.db is None:
        return
    users = mongo.db[settings.mongo_collection_users]
    await users.create_index("email", unique=True)
    await users.create_index([("created_at", -1)])
    inspections = mongo.db[settings.mongo_collection_inspections]
    await inspections.create_index([("timestamp", -1)])


def disconnect() -> None:
    if mongo.client is not None:
        mongo.client.close()
    mongo.client = None
    mongo.db = None


def inspections_collection():
    if mongo.db is None:
        raise RuntimeError("MongoDB not connected")
    return mongo.db[settings.mongo_collection_inspections]


def users_collection():
    if mongo.db is None:
        raise RuntimeError("MongoDB not connected")
    return mongo.db[settings.mongo_collection_users]