from dotenv import load_dotenv
from pathlib import Path

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

import os
import uuid
import logging
import jwt
import bcrypt
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from fastapi import FastAPI, APIRouter, HTTPException, Depends, Request, Query
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, Field, EmailStr, ConfigDict

# ---------- Setup ----------
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

JWT_SECRET = os.environ['JWT_SECRET']
JWT_ALGORITHM = "HS256"

app = FastAPI(title="AquaShop API")
api = APIRouter(prefix="/api")
security = HTTPBearer(auto_error=False)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ---------- Helpers ----------
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')


def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode('utf-8'), hashed.encode('utf-8'))


def create_access_token(user_id: str, email: str, role: str) -> str:
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "exp": datetime.now(timezone.utc) + timedelta(days=7),
        "type": "access",
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


async def get_current_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)):
    if not credentials:
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")
    user = await db.users.find_one({"id": payload["sub"]}, {"_id": 0, "password_hash": 0})
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user


async def require_admin(user=Depends(get_current_user)):
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------- Models ----------
class RegisterIn(BaseModel):
    name: str
    email: EmailStr
    password: str = Field(min_length=6)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: str
    name: str
    email: str
    role: str


class AuthOut(BaseModel):
    user: UserOut
    token: str


class CategoryIn(BaseModel):
    name: str
    slug: str
    description: Optional[str] = ""
    image_url: Optional[str] = ""


class Category(CategoryIn):
    id: str


class ProductIn(BaseModel):
    name: str
    slug: str
    description: str
    price: float
    stock: int = 0
    category_id: str
    image_url: str
    gallery: List[str] = []
    care_level: str = "Easy"  # Easy / Moderate / Hard
    tank_size: str = ""
    water_type: str = "Freshwater"
    featured: bool = False


class Product(ProductIn):
    id: str
    created_at: str


class CouponIn(BaseModel):
    code: str
    discount_percent: float = Field(ge=0, le=100)
    active: bool = True


class Coupon(CouponIn):
    id: str


class ShippingZoneIn(BaseModel):
    name: str
    countries: List[str] = []
    fee: float = 0.0
    estimated_days: str = "3-5"


class ShippingZone(ShippingZoneIn):
    id: str


class CartItemIn(BaseModel):
    product_id: str
    quantity: int = Field(ge=1)


class CheckoutIn(BaseModel):
    items: List[CartItemIn]
    shipping_name: str
    shipping_address: str
    shipping_city: str
    shipping_country: str
    shipping_zone_id: Optional[str] = None
    coupon_code: Optional[str] = None


class OrderItem(BaseModel):
    product_id: str
    product_name: str
    image_url: str
    price: float
    quantity: int


class Order(BaseModel):
    id: str
    user_id: str
    user_email: str
    items: List[OrderItem]
    subtotal: float
    discount: float
    shipping_fee: float
    total: float
    coupon_code: Optional[str] = None
    shipping_name: str
    shipping_address: str
    shipping_city: str
    shipping_country: str
    status: str = "pending"
    created_at: str


# ---------- Auth Routes ----------
@api.post("/auth/register", response_model=AuthOut)
async def register(payload: RegisterIn):
    email = payload.email.lower()
    existing = await db.users.find_one({"email": email})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    uid = str(uuid.uuid4())
    doc = {
        "id": uid,
        "name": payload.name,
        "email": email,
        "password_hash": hash_password(payload.password),
        "role": "user",
        "created_at": now_iso(),
    }
    await db.users.insert_one(doc)
    token = create_access_token(uid, email, "user")
    return AuthOut(user=UserOut(id=uid, name=payload.name, email=email, role="user"), token=token)


@api.post("/auth/login", response_model=AuthOut)
async def login(payload: LoginIn):
    email = payload.email.lower()
    user = await db.users.find_one({"email": email})
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_access_token(user["id"], user["email"], user["role"])
    return AuthOut(
        user=UserOut(id=user["id"], name=user["name"], email=user["email"], role=user["role"]),
        token=token,
    )


@api.get("/auth/me", response_model=UserOut)
async def me(user=Depends(get_current_user)):
    return UserOut(**user)


# ---------- Category Routes ----------
@api.get("/categories", response_model=List[Category])
async def list_categories():
    items = await db.categories.find({}, {"_id": 0}).to_list(200)
    return items


@api.post("/categories", response_model=Category)
async def create_category(payload: CategoryIn, _=Depends(require_admin)):
    cid = str(uuid.uuid4())
    doc = {"id": cid, **payload.model_dump()}
    await db.categories.insert_one(doc)
    return Category(**doc)


@api.put("/categories/{cid}", response_model=Category)
async def update_category(cid: str, payload: CategoryIn, _=Depends(require_admin)):
    res = await db.categories.update_one({"id": cid}, {"$set": payload.model_dump()})
    if res.matched_count == 0:
        raise HTTPException(404, "Category not found")
    doc = await db.categories.find_one({"id": cid}, {"_id": 0})
    return Category(**doc)


@api.delete("/categories/{cid}")
async def delete_category(cid: str, _=Depends(require_admin)):
    await db.categories.delete_one({"id": cid})
    return {"ok": True}


# ---------- Product Routes ----------
@api.get("/products", response_model=List[Product])
async def list_products(
    category_id: Optional[str] = None,
    water_type: Optional[str] = None,
    featured: Optional[bool] = None,
    search: Optional[str] = None,
    limit: int = Query(100, le=200),
):
    query = {}
    if category_id:
        query["category_id"] = category_id
    if water_type:
        query["water_type"] = water_type
    if featured is not None:
        query["featured"] = featured
    if search:
        query["name"] = {"$regex": search, "$options": "i"}
    items = await db.products.find(query, {"_id": 0}).to_list(limit)
    return items


@api.get("/products/{pid}", response_model=Product)
async def get_product(pid: str):
    doc = await db.products.find_one({"id": pid}, {"_id": 0})
    if not doc:
        raise HTTPException(404, "Product not found")
    return Product(**doc)


@api.post("/products", response_model=Product)
async def create_product(payload: ProductIn, _=Depends(require_admin)):
    pid = str(uuid.uuid4())
    doc = {"id": pid, "created_at": now_iso(), **payload.model_dump()}
    await db.products.insert_one(doc)
    return Product(**doc)


@api.put("/products/{pid}", response_model=Product)
async def update_product(pid: str, payload: ProductIn, _=Depends(require_admin)):
    res = await db.products.update_one({"id": pid}, {"$set": payload.model_dump()})
    if res.matched_count == 0:
        raise HTTPException(404, "Product not found")
    doc = await db.products.find_one({"id": pid}, {"_id": 0})
    return Product(**doc)


@api.delete("/products/{pid}")
async def delete_product(pid: str, _=Depends(require_admin)):
    await db.products.delete_one({"id": pid})
    return {"ok": True}


# ---------- Coupon Routes ----------
@api.get("/coupons", response_model=List[Coupon])
async def list_coupons(_=Depends(require_admin)):
    items = await db.coupons.find({}, {"_id": 0}).to_list(200)
    return items


@api.post("/coupons", response_model=Coupon)
async def create_coupon(payload: CouponIn, _=Depends(require_admin)):
    cid = str(uuid.uuid4())
    doc = {"id": cid, **payload.model_dump()}
    doc["code"] = doc["code"].upper()
    await db.coupons.insert_one(doc)
    return Coupon(**doc)


@api.delete("/coupons/{cid}")
async def delete_coupon(cid: str, _=Depends(require_admin)):
    await db.coupons.delete_one({"id": cid})
    return {"ok": True}


@api.get("/coupons/validate/{code}")
async def validate_coupon(code: str):
    doc = await db.coupons.find_one({"code": code.upper(), "active": True}, {"_id": 0})
    if not doc:
        raise HTTPException(404, "Coupon invalid or expired")
    return doc


# ---------- Shipping Zone Routes ----------
@api.get("/shipping-zones", response_model=List[ShippingZone])
async def list_shipping_zones():
    items = await db.shipping_zones.find({}, {"_id": 0}).to_list(200)
    return items


@api.post("/shipping-zones", response_model=ShippingZone)
async def create_shipping_zone(payload: ShippingZoneIn, _=Depends(require_admin)):
    zid = str(uuid.uuid4())
    doc = {"id": zid, **payload.model_dump()}
    await db.shipping_zones.insert_one(doc)
    return ShippingZone(**doc)


@api.delete("/shipping-zones/{zid}")
async def delete_shipping_zone(zid: str, _=Depends(require_admin)):
    await db.shipping_zones.delete_one({"id": zid})
    return {"ok": True}


# ---------- Order Routes ----------
@api.post("/orders/checkout", response_model=Order)
async def checkout(payload: CheckoutIn, user=Depends(get_current_user)):
    if not payload.items:
        raise HTTPException(400, "Cart is empty")
    subtotal = 0.0
    order_items: List[OrderItem] = []
    for it in payload.items:
        p = await db.products.find_one({"id": it.product_id}, {"_id": 0})
        if not p:
            raise HTTPException(404, f"Product {it.product_id} not found")
        if p["stock"] < it.quantity:
            raise HTTPException(400, f"Insufficient stock for {p['name']}")
        line = float(p["price"]) * it.quantity
        subtotal += line
        order_items.append(OrderItem(
            product_id=p["id"], product_name=p["name"],
            image_url=p["image_url"], price=float(p["price"]),
            quantity=it.quantity,
        ))

    discount = 0.0
    coupon_code = None
    if payload.coupon_code:
        c = await db.coupons.find_one({"code": payload.coupon_code.upper(), "active": True}, {"_id": 0})
        if c:
            discount = round(subtotal * (c["discount_percent"] / 100.0), 2)
            coupon_code = c["code"]

    shipping_fee = 0.0
    if payload.shipping_zone_id:
        z = await db.shipping_zones.find_one({"id": payload.shipping_zone_id}, {"_id": 0})
        if z:
            shipping_fee = float(z["fee"])

    total = round(subtotal - discount + shipping_fee, 2)

    # Decrement stock
    for it in payload.items:
        await db.products.update_one({"id": it.product_id}, {"$inc": {"stock": -it.quantity}})

    oid = str(uuid.uuid4())
    order_doc = {
        "id": oid,
        "user_id": user["id"],
        "user_email": user["email"],
        "items": [i.model_dump() for i in order_items],
        "subtotal": round(subtotal, 2),
        "discount": discount,
        "shipping_fee": shipping_fee,
        "total": total,
        "coupon_code": coupon_code,
        "shipping_name": payload.shipping_name,
        "shipping_address": payload.shipping_address,
        "shipping_city": payload.shipping_city,
        "shipping_country": payload.shipping_country,
        "status": "pending",
        "created_at": now_iso(),
    }
    await db.orders.insert_one(order_doc)
    return Order(**order_doc)


@api.get("/orders/my", response_model=List[Order])
async def my_orders(user=Depends(get_current_user)):
    items = await db.orders.find({"user_id": user["id"]}, {"_id": 0}).sort("created_at", -1).to_list(100)
    return items


@api.get("/orders", response_model=List[Order])
async def list_all_orders(_=Depends(require_admin)):
    items = await db.orders.find({}, {"_id": 0}).sort("created_at", -1).to_list(500)
    return items


@api.put("/orders/{oid}/status")
async def update_order_status(oid: str, status: str, _=Depends(require_admin)):
    valid = ["pending", "processing", "shipped", "delivered", "cancelled"]
    if status not in valid:
        raise HTTPException(400, f"Invalid status. Must be one of {valid}")
    res = await db.orders.update_one({"id": oid}, {"$set": {"status": status}})
    if res.matched_count == 0:
        raise HTTPException(404, "Order not found")
    return {"ok": True}


# ---------- Admin Stats ----------
@api.get("/admin/stats")
async def admin_stats(_=Depends(require_admin)):
    total_products = await db.products.count_documents({})
    total_orders = await db.orders.count_documents({})
    total_users = await db.users.count_documents({"role": "user"})
    orders = await db.orders.find({}, {"_id": 0, "total": 1}).to_list(10000)
    revenue = round(sum(o["total"] for o in orders), 2)
    return {
        "total_products": total_products,
        "total_orders": total_orders,
        "total_users": total_users,
        "revenue": revenue,
    }


@api.get("/")
async def root():
    return {"message": "AquaShop API", "status": "ok"}


# ---------- Seed ----------
SEED_CATEGORIES = [
    {"name": "Freshwater Fish", "slug": "freshwater", "description": "Colorful freshwater species", "image_url": "https://images.pexels.com/photos/2564496/pexels-photo-2564496.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940"},
    {"name": "Saltwater Fish", "slug": "saltwater", "description": "Vibrant marine species", "image_url": "https://images.pexels.com/photos/29704981/pexels-photo-29704981.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940"},
    {"name": "Shrimp & Inverts", "slug": "shrimp", "description": "Freshwater shrimp and invertebrates", "image_url": "https://images.pexels.com/photos/15932430/pexels-photo-15932430.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940"},
    {"name": "Aquatic Plants", "slug": "plants", "description": "Live aquatic plants", "image_url": "https://images.pexels.com/photos/33445023/pexels-photo-33445023.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940"},
]

SEED_PRODUCTS_BASE = [
    # Freshwater
    {"name": "Siamese Fighting Betta (Halfmoon)", "slug": "betta-halfmoon", "description": "Stunning halfmoon Betta splendens with vibrant flowing fins. Peaceful when kept solo.", "price": 24.99, "stock": 18, "cat_slug": "freshwater", "image_url": "https://images.pexels.com/photos/29704981/pexels-photo-29704981.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Easy", "tank_size": "5+ gallons", "water_type": "Freshwater", "featured": True},
    {"name": "Neon Tetra (Group of 10)", "slug": "neon-tetra", "description": "Iconic schooling fish with electric blue and red stripes. Best in groups of 6+.", "price": 19.50, "stock": 30, "cat_slug": "freshwater", "image_url": "https://images.pexels.com/photos/2564496/pexels-photo-2564496.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Easy", "tank_size": "10+ gallons", "water_type": "Freshwater", "featured": True},
    {"name": "Angelfish Silver Veil", "slug": "angelfish-silver", "description": "Elegant Pterophyllum scalare with flowing fins. Semi-aggressive centerpiece fish.", "price": 34.00, "stock": 8, "cat_slug": "freshwater", "image_url": "https://images.pexels.com/photos/12647649/pexels-photo-12647649.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Moderate", "tank_size": "30+ gallons", "water_type": "Freshwater", "featured": False},
    {"name": "Discus Turquoise Adult", "slug": "discus-turquoise", "description": "The king of aquarium fish. Requires stable warm soft water. Show-quality specimen.", "price": 129.00, "stock": 4, "cat_slug": "freshwater", "image_url": "https://images.pexels.com/photos/15932430/pexels-photo-15932430.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Hard", "tank_size": "55+ gallons", "water_type": "Freshwater", "featured": True},
    # Saltwater
    {"name": "Ocellaris Clownfish (Pair)", "slug": "clownfish-pair", "description": "Captive-bred Amphiprion ocellaris pair. Perfect for reef tanks with anemones.", "price": 89.00, "stock": 12, "cat_slug": "saltwater", "image_url": "https://images.pexels.com/photos/29704981/pexels-photo-29704981.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Easy", "tank_size": "20+ gallons", "water_type": "Saltwater", "featured": True},
    {"name": "Blue Tang", "slug": "blue-tang", "description": "Iconic Paracanthurus hepatus. Needs a mature reef setup with plenty of swimming room.", "price": 149.00, "stock": 5, "cat_slug": "saltwater", "image_url": "https://images.pexels.com/photos/18229778/pexels-photo-18229778.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Moderate", "tank_size": "100+ gallons", "water_type": "Saltwater", "featured": True},
    {"name": "Yellow Watchman Goby", "slug": "yellow-goby", "description": "Peaceful reef-safe goby that pairs beautifully with pistol shrimp.", "price": 39.00, "stock": 10, "cat_slug": "saltwater", "image_url": "https://images.pexels.com/photos/2564496/pexels-photo-2564496.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Easy", "tank_size": "20+ gallons", "water_type": "Saltwater", "featured": False},
    # Shrimp
    {"name": "Cherry Shrimp (Pack of 10)", "slug": "cherry-shrimp", "description": "Bright red Neocaridina davidi. Great algae eaters, super beginner friendly.", "price": 22.00, "stock": 40, "cat_slug": "shrimp", "image_url": "https://images.pexels.com/photos/15932430/pexels-photo-15932430.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Easy", "tank_size": "5+ gallons", "water_type": "Freshwater", "featured": True},
    {"name": "Amano Shrimp (Pack of 5)", "slug": "amano-shrimp", "description": "The best algae-eating shrimp for planted tanks. Caridina multidentata.", "price": 18.00, "stock": 25, "cat_slug": "shrimp", "image_url": "https://images.pexels.com/photos/12647649/pexels-photo-12647649.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Easy", "tank_size": "10+ gallons", "water_type": "Freshwater", "featured": False},
    # Plants
    {"name": "Anubias Nana (Potted)", "slug": "anubias-nana", "description": "Low-light hardy plant. Attach to driftwood or rocks. Great for beginners.", "price": 12.00, "stock": 50, "cat_slug": "plants", "image_url": "https://images.pexels.com/photos/33445023/pexels-photo-33445023.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Easy", "tank_size": "Any", "water_type": "Freshwater", "featured": False},
    {"name": "Amazon Sword (Large)", "slug": "amazon-sword", "description": "Classic centerpiece plant for larger aquariums. Root feeder.", "price": 15.50, "stock": 22, "cat_slug": "plants", "image_url": "https://images.pexels.com/photos/38337981/pexels-photo-38337981.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940", "care_level": "Easy", "tank_size": "20+ gallons", "water_type": "Freshwater", "featured": True},
]

SEED_ZONES = [
    {"name": "Domestic (USA)", "countries": ["US"], "fee": 15.00, "estimated_days": "2-3"},
    {"name": "North America", "countries": ["CA", "MX"], "fee": 35.00, "estimated_days": "4-6"},
    {"name": "Europe Express", "countries": ["UK", "DE", "FR", "IT", "ES"], "fee": 55.00, "estimated_days": "3-5"},
    {"name": "Rest of World", "countries": ["*"], "fee": 79.00, "estimated_days": "7-10"},
]

SEED_COUPONS = [
    {"code": "WELCOME10", "discount_percent": 10, "active": True},
    {"code": "FISHY20", "discount_percent": 20, "active": True},
]


async def seed_admin():
    admin_email = os.environ["ADMIN_EMAIL"].lower()
    admin_password = os.environ["ADMIN_PASSWORD"]
    existing = await db.users.find_one({"email": admin_email})
    if not existing:
        await db.users.insert_one({
            "id": str(uuid.uuid4()),
            "name": "Admin",
            "email": admin_email,
            "password_hash": hash_password(admin_password),
            "role": "admin",
            "created_at": now_iso(),
        })
        logger.info(f"Seeded admin: {admin_email}")
    elif not verify_password(admin_password, existing["password_hash"]):
        await db.users.update_one(
            {"email": admin_email},
            {"$set": {"password_hash": hash_password(admin_password), "role": "admin"}}
        )
        logger.info(f"Updated admin password for {admin_email}")


async def seed_data():
    # Categories
    slug_to_id = {}
    for c in SEED_CATEGORIES:
        existing = await db.categories.find_one({"slug": c["slug"]})
        if existing:
            slug_to_id[c["slug"]] = existing["id"]
        else:
            cid = str(uuid.uuid4())
            await db.categories.insert_one({"id": cid, **c})
            slug_to_id[c["slug"]] = cid

    # Products
    for p in SEED_PRODUCTS_BASE:
        existing = await db.products.find_one({"slug": p["slug"]})
        if existing:
            continue
        prod = {
            "id": str(uuid.uuid4()),
            "name": p["name"],
            "slug": p["slug"],
            "description": p["description"],
            "price": p["price"],
            "stock": p["stock"],
            "category_id": slug_to_id.get(p["cat_slug"], ""),
            "image_url": p["image_url"],
            "gallery": [],
            "care_level": p["care_level"],
            "tank_size": p["tank_size"],
            "water_type": p["water_type"],
            "featured": p["featured"],
            "created_at": now_iso(),
        }
        await db.products.insert_one(prod)

    # Shipping zones
    for z in SEED_ZONES:
        existing = await db.shipping_zones.find_one({"name": z["name"]})
        if not existing:
            await db.shipping_zones.insert_one({"id": str(uuid.uuid4()), **z})

    # Coupons
    for c in SEED_COUPONS:
        existing = await db.coupons.find_one({"code": c["code"]})
        if not existing:
            await db.coupons.insert_one({"id": str(uuid.uuid4()), **c})


@app.on_event("startup")
async def startup():
    await db.users.create_index("email", unique=True)
    await db.products.create_index("slug", unique=True)
    await db.categories.create_index("slug", unique=True)
    await db.coupons.create_index("code", unique=True)
    await seed_admin()
    await seed_data()
    logger.info("Startup complete")


@app.on_event("shutdown")
async def shutdown():
    client.close()


app.include_router(api)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=False,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)

