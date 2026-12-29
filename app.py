from flask import Flask, Response, abort, render_template, request, redirect, url_for, session, send_from_directory, jsonify
from functools import wraps
import hmac
import math
import os
import re
import secrets
import sqlite3
import uuid
import json
from PIL import Image, UnidentifiedImageError
from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from datetime import datetime, timezone
from inference.predict_disease import is_crop_disease_model_available, predict_crop_disease
from inference.predict_grain import predict_wheat_defect_cls, predict_wheat_impurity, predict_wheat_quality
from core.sensor_engine import CropEchoEngine
from core import grain_grading, marketplace_service, satellite_service, sustainability_service, yield_model
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from rag_engine import get_rag_advice

# Load the environment variables from the .env file
load_dotenv()

app = Flask(__name__)

# --- CONFIGURATION (SECURE VERSION) ---
# We use os.getenv to pull the keys from your hidden .env file
AGRO_API_KEY = os.getenv("AGRO_API_KEY")
secret_key = os.getenv("SECRET_KEY")
if not secret_key:
    raise RuntimeError("SECRET_KEY environment variable must be set")
app.secret_key = secret_key
WEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "0") == "1",
)

app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB upload cap
UPLOAD_FOLDER = os.path.join(app.instance_path, 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

Image.MAX_IMAGE_PIXELS = 25_000_000

_ALLOWED_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}
_EXT_TO_IMAGE_FORMATS = {
    '.png': {'PNG'},
    '.jpg': {'JPEG'},
    '.jpeg': {'JPEG'},
    '.webp': {'WEBP'},
}
_STORED_IMAGE_RE = re.compile(r'^[0-9a-f]{32}\.(?:png|jpg|jpeg|webp)$')


def _safe_unlink(path):
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _has_valid_image_header(header):
    if header.startswith(b'\x89PNG\r\n\x1a\n'):
        return True
    if header.startswith(b'\xff\xd8\xff'):
        return True
    if len(header) >= 12 and header[:4] == b'RIFF' and header[8:12] == b'WEBP':
        return True
    return False


def _user_upload_dir(owner_id):
    user_dir = os.path.join(app.config['UPLOAD_FOLDER'], f'user_{owner_id}')
    os.makedirs(user_dir, exist_ok=True)
    return user_dir


def _save_validated_image(file_storage, owner_id):
    raw_name = file_storage.filename or ''
    safe_name = secure_filename(raw_name)
    ext = os.path.splitext(safe_name)[1].lower()
    if not safe_name or ext not in _ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("Only PNG, JPG, JPEG, and WEBP images are allowed.")

    stream = file_storage.stream
    pos = stream.tell()
    try:
        header = stream.read(16)
        if not _has_valid_image_header(header):
            raise ValueError("Uploaded file is not a valid image.")
        stream.seek(pos)
        try:
            with Image.open(stream) as img:
                if img.format not in _EXT_TO_IMAGE_FORMATS[ext]:
                    raise ValueError("Uploaded image format does not match file extension.")
                img.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
            raise ValueError("Uploaded file is not a valid or safe image.") from e
    finally:
        stream.seek(pos)

    stored_name = f"{uuid.uuid4().hex}{ext}"
    filepath = os.path.join(_user_upload_dir(owner_id), stored_name)
    file_storage.save(filepath)
    return filepath, stored_name


@app.after_request
def set_security_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    return response


@app.errorhandler(413)
def file_too_large(_err):
    if request.path.startswith('/api/'):
        return jsonify({"error": "File too large (max 10 MB)"}), 413
    return "File too large (max 10 MB)", 413


@app.route('/uploads/<filename>')
@login_required
def serve_uploaded_image(filename):
    if not _STORED_IMAGE_RE.fullmatch(filename):
        abort(404)
    user_dir = os.path.join(app.config['UPLOAD_FOLDER'], f'user_{current_user.id}')
    return send_from_directory(user_dir, filename)

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///cropecho.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


# --- SECURITY SETUP ---
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login' # If someone tries to access the dashboard, redirect them here
login_manager.login_message_category = "error"

@login_manager.user_loader
def load_user(user_id):
    if isinstance(user_id, bool):
        return None
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return None
    if not (1 <= uid <= 2**63 - 1):
        return None
    return db.session.get(User, uid)

# --- CSRF PROTECTION ---
_CSRF_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_CSRF_EXEMPT_ENDPOINTS = {"receive_sensor_data"}  # Protected by X-Sensor-Token.


def get_csrf_token():
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


_SCAN_ADVICE_PREFIXES = (
    ("[success] ", ("KB-Grounded (Unvalidated)", "status-green", "ph-book-open", "AI Agronomist Advice:")),
    ("[empty_evidence] ", ("No KB Evidence", "status-amber", "ph-warning-circle", "System Note:")),
    ("[no_store] ", ("KB Unavailable", "status-slate", "ph-database", "System Note:")),
    ("[provider_error] ", ("AI Provider Unavailable", "status-red", "ph-cloud-slash", "System Note:")),
)


def format_scan_advice(raw_advice):
    text_val = raw_advice if isinstance(raw_advice, str) else ""
    for prefix, meta in _SCAN_ADVICE_PREFIXES:
        if text_val.startswith(prefix):
            return (*meta, text_val[len(prefix):])
    return ("Legacy / Unclassified", "status-slate", "ph-info", "Recorded Note:", text_val)


@app.context_processor
def inject_csrf_token():
    return {
        "csrf_token": get_csrf_token,
        "format_scan_advice": format_scan_advice,
    }


@app.before_request
def enforce_csrf():
    if request.method not in _CSRF_METHODS:
        return None
    if request.endpoint in _CSRF_EXEMPT_ENDPOINTS:
        return None
    # Keep unauthenticated API calls returning 401 from @api_login_required.
    if request.path.startswith("/api/") and not current_user.is_authenticated:
        return None
    expected = session.get("csrf_token")
    provided = request.form.get("csrf_token") or request.headers.get("X-CSRFToken")
    if (
        not expected
        or not provided
        or not isinstance(expected, str)
        or not isinstance(provided, str)
        or not hmac.compare_digest(expected.encode('utf-8'), provided.encode('utf-8'))
    ):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Invalid or missing CSRF token"}), 400
        return "Invalid or missing CSRF token", 400

# --- NEW RELATIONAL MODELS ---

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False) # NEW: Encrypted password
    farms = db.relationship('Farm', backref='owner', lazy=True, cascade='all, delete-orphan')

class Farm(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    crop_type = db.Column(db.String(50))
    # boundary_coords stores the Polygon/GeoJSON string from the map
    boundary_coords = db.Column(db.Text, nullable=True) 
    center_lat = db.Column(db.Float, nullable=False)
    center_lon = db.Column(db.Float, nullable=False)
    sowing_date = db.Column(db.Date, nullable=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id', ondelete='CASCADE'), nullable=False)
    # Relationships: deleting a farm cascades to its telemetry records, scans, and satellite polygons
    records = db.relationship('FieldRecord', backref='farm', lazy=True, cascade='all, delete-orphan')
    scans = db.relationship('ScanHistory', backref='farm', lazy=True, cascade='all, delete-orphan')
    satellite_polygons = db.relationship('SatellitePolygon', backref='farm', lazy=True, cascade='all, delete-orphan')
    irrigation_logs = db.relationship('IrrigationLog', backref='farm', lazy=True, cascade='all, delete-orphan')
    harvest_records = db.relationship('HarvestRecord', backref='farm', lazy=True, cascade='all, delete-orphan')

class IrrigationLog(db.Model):
    __tablename__ = 'irrigation_log'
    __table_args__ = (
        db.Index('ix_irrigation_farm_date', 'farm_id', 'irrigation_date'),
    )
    id = db.Column(db.Integer, primary_key=True)
    farm_id = db.Column(db.Integer, db.ForeignKey('farm.id', ondelete='CASCADE'), nullable=False)
    irrigation_date = db.Column(db.Date, nullable=False)
    runtime_minutes = db.Column(db.Float, nullable=False)
    flow_lpm = db.Column(db.Float, nullable=False)
    water_m3 = db.Column(db.Float, nullable=False)
    energy_kwh = db.Column(db.Float, nullable=True)
    note = db.Column(db.String(200), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

class HarvestRecord(db.Model):
    __tablename__ = 'harvest_record'
    __table_args__ = (
        db.Index('ix_harvest_farm_date', 'farm_id', 'harvest_date'),
    )
    id = db.Column(db.Integer, primary_key=True)
    farm_id = db.Column(db.Integer, db.ForeignKey('farm.id', ondelete='CASCADE'), nullable=False)
    harvest_date = db.Column(db.Date, nullable=False)
    yield_tonnes = db.Column(db.Float, nullable=False)
    area_ha = db.Column(db.Float, nullable=True)
    note = db.Column(db.String(200), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

class SatellitePolygon(db.Model):
    __tablename__ = 'satellite_polygon'
    __table_args__ = (
        db.UniqueConstraint('farm_id', 'provider', name='uq_sat_poly_farm_provider'),
    )
    id = db.Column(db.Integer, primary_key=True)
    farm_id = db.Column(db.Integer, db.ForeignKey('farm.id', ondelete='CASCADE'), nullable=False, index=True)
    provider = db.Column(db.String(20), nullable=False, default='agromonitoring')
    provider_poly_id = db.Column(db.String(128), nullable=True)
    area_ha = db.Column(db.Float, nullable=True)
    geometry_hash = db.Column(db.String(64), nullable=False)
    sync_status = db.Column(db.String(20), nullable=False, default='pending')
    last_error = db.Column(db.String(255), nullable=True)
    latest_scene_id = db.Column(db.String(128), nullable=True)
    last_synced_at = db.Column(db.DateTime, nullable=True)
    observations = db.relationship('NdviObservation', backref='polygon', lazy=True, cascade='all, delete-orphan')

class NdviObservation(db.Model):
    __tablename__ = 'ndvi_observation'
    __table_args__ = (
        db.UniqueConstraint('polygon_id', 'scene_date', 'source', name='uq_ndvi_poly_date_src'),
        db.Index('ix_ndvi_obs_poly_date', 'polygon_id', 'scene_date'),
    )
    id = db.Column(db.Integer, primary_key=True)
    polygon_id = db.Column(db.Integer, db.ForeignKey('satellite_polygon.id', ondelete='CASCADE'), nullable=False)
    scene_date = db.Column(db.Date, nullable=False)
    source = db.Column(db.String(20), nullable=False, default='s2')
    ndvi_mean = db.Column(db.Float, nullable=False)
    ndvi_median = db.Column(db.Float, nullable=True)
    ndvi_min = db.Column(db.Float, nullable=True)
    ndvi_max = db.Column(db.Float, nullable=True)
    ndvi_std = db.Column(db.Float, nullable=True)
    cloud_cover_pct = db.Column(db.Float, nullable=True)
    valid_pixel_pct = db.Column(db.Float, nullable=True)
    fetched_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

class ScanHistory(db.Model):
    __table_args__ = (
        db.Index('ix_scan_history_farm_ts', 'farm_id', 'timestamp'),
    )
    id = db.Column(db.Integer, primary_key=True)
    farm_id = db.Column(db.Integer, db.ForeignKey('farm.id', ondelete='CASCADE'), nullable=False)
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    disease = db.Column(db.String(100))
    advice = db.Column(db.Text)

class FieldRecord(db.Model):
    __table_args__ = (
        db.Index('ix_field_record_farm_ts', 'farm_id', 'timestamp'),
    )
    id = db.Column(db.Integer, primary_key=True)
    moisture = db.Column(db.Float)
    ndvi = db.Column(db.Float)
    advice = db.Column(db.Text)
    # Use the lambda function to ensure it generates a fresh UTC timestamp on every insert
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    farm_id = db.Column(db.Integer, db.ForeignKey('farm.id', ondelete='CASCADE'), nullable=False)


class GrainScan(db.Model):
    __tablename__ = 'grain_scan'
    __table_args__ = (
        db.Index('ix_grain_scan_user_ts', 'user_id', 'created_at'),
    )
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id', ondelete='CASCADE'), nullable=False)
    farm_id = db.Column(db.Integer, db.ForeignKey('farm.id', ondelete='SET NULL'), nullable=True)
    image_filename = db.Column(db.String(64), nullable=False)
    healthy_count = db.Column(db.Integer, nullable=False, default=0)
    bad_count = db.Column(db.Integer, nullable=False, default=0)
    impurity_count = db.Column(db.Integer, nullable=False, default=0)
    total_count = db.Column(db.Integer, nullable=False, default=0)
    healthy_pct = db.Column(db.Float, nullable=False, default=0.0)
    grade = db.Column(db.String(20), nullable=False, default='Ungraded')
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))


class MarketListing(db.Model):
    __tablename__ = 'market_listing'
    __table_args__ = (
        db.Index('ix_market_listing_type_status', 'listing_type', 'status', 'created_at'),
    )
    id = db.Column(db.Integer, primary_key=True)
    seller_id = db.Column(db.Integer, db.ForeignKey('user.id', ondelete='CASCADE'), nullable=False)
    farm_id = db.Column(db.Integer, db.ForeignKey('farm.id', ondelete='SET NULL'), nullable=True)
    grain_scan_id = db.Column(db.Integer, db.ForeignKey('grain_scan.id', ondelete='SET NULL'), nullable=True)
    listing_type = db.Column(db.String(20), nullable=False)
    category = db.Column(db.String(40), nullable=False)
    title = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text, nullable=True)
    price_inr = db.Column(db.Float, nullable=False)
    unit = db.Column(db.String(20), nullable=False)
    quantity = db.Column(db.Float, nullable=False)
    location = db.Column(db.String(100), nullable=False)
    status = db.Column(db.String(16), nullable=False, default='active')
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    inquiries = db.relationship('MarketInquiry', backref='listing', lazy=True, cascade='all, delete-orphan')


class MarketInquiry(db.Model):
    __tablename__ = 'market_inquiry'
    __table_args__ = (
        db.Index('ix_market_inquiry_listing_ts', 'listing_id', 'created_at'),
    )
    id = db.Column(db.Integer, primary_key=True)
    listing_id = db.Column(db.Integer, db.ForeignKey('market_listing.id', ondelete='CASCADE'), nullable=False)
    buyer_id = db.Column(db.Integer, db.ForeignKey('user.id', ondelete='CASCADE'), nullable=False)
    message = db.Column(db.String(500), nullable=False)
    contact_info = db.Column(db.String(120), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))


def init_db():
    with app.app_context():
        db.create_all()
        if db.engine.dialect.name == 'sqlite':
            with db.engine.begin() as conn:
                conn.execute(text("PRAGMA journal_mode=WAL"))
                columns = {row[1] for row in conn.execute(text("PRAGMA table_info(farm)")).fetchall()}
                if 'sowing_date' not in columns:
                    conn.execute(text("ALTER TABLE farm ADD COLUMN sowing_date DATE"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_field_record_farm_ts ON field_record (farm_id, timestamp)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_scan_history_farm_ts ON scan_history (farm_id, timestamp)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_ndvi_obs_poly_date ON ndvi_observation (polygon_id, scene_date)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_irrigation_farm_date ON irrigation_log (farm_id, irrigation_date)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_harvest_farm_date ON harvest_record (farm_id, harvest_date)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_grain_scan_user_ts ON grain_scan (user_id, created_at)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_market_listing_type_status ON market_listing (listing_type, status, created_at)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_market_inquiry_listing_ts ON market_inquiry (listing_id, created_at)"))


@app.cli.command('init-db')
def init_db_command():
    init_db()
    print("Database initialized.")

@app.route('/')
def index():
    # Only load farms if the user is actually logged in
    if current_user.is_authenticated:
        farms = current_user.farms
    else:
        farms = []
    return render_template('index.html', farms=farms)

# --- AUTHENTICATION ROUTES ---
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = request.form.get('password') or ''

        if not (1 <= len(username) <= 80):
            return render_template('register.html', error="Username is required and must be 80 characters or fewer."), 400
        if len(password) < 8 or len(password) > 256:
            return render_template('register.html', error="Password must be between 8 and 256 characters."), 400

        # Check if user already exists
        if User.query.filter_by(username=username).first():
            return render_template('register.html', error="Username already exists!"), 400

        # Create new user with HASHED password
        hashed_pw = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = User(username=username, password_hash=hashed_pw)
        
        try:
            db.session.add(new_user)
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            return render_template('register.html', error="Username already exists!"), 400
        except Exception as e:
            db.session.rollback()
            print(f"Register DB error: {type(e).__name__}")
            return render_template('register.html', error="Unable to create account right now. Please try again."), 500
        
        # Rotate session and CSRF token on authentication
        session.clear()
        login_user(new_user)
        session['csrf_token'] = secrets.token_urlsafe(32)
        return redirect(url_for('dashboard'))
        
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = request.form.get('password') or ''
        user = User.query.filter_by(username=username).first()

        # Verify the encrypted password
        if user and check_password_hash(user.password_hash, password):
            session.clear()
            login_user(user)
            session['csrf_token'] = secrets.token_urlsafe(32)
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error="Invalid username or password."), 401

    return render_template('login.html')

@app.route('/logout', methods=['POST'])
@login_required
def logout():
    logout_user()
    session.clear()
    return redirect(url_for('index'))

_ALLOWED_CROPS = {"Wheat", "Paddy", "Cotton"}
_ALLOWED_GEOJSON_TYPES = {"Feature", "FeatureCollection", "Polygon", "MultiPolygon"}
_MAX_BOUNDARY_BYTES = 50_000


def _reject_constant(_val):
    raise ValueError("Invalid JSON constant.")


def _check_json_depth(raw_text, max_depth):
    depth = 0
    in_string = False
    escaped = False
    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch in '{[':
                depth += 1
                if depth > max_depth:
                    raise ValueError("JSON nesting depth exceeded.")
            elif ch in '}]':
                depth -= 1
                if depth < 0:
                    raise ValueError("Malformed JSON brackets.")


def _parse_bounded_json(raw_text, max_bytes, max_depth):
    if not isinstance(raw_text, str):
        raise ValueError("Invalid JSON payload.")
    if len(raw_text.encode('utf-8')) > max_bytes:
        raise ValueError("JSON payload is too large.")
    _check_json_depth(raw_text, max_depth)
    try:
        return json.loads(raw_text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError, RecursionError) as e:
        raise ValueError("Invalid JSON payload.") from e


def _is_valid_geojson_geometry(obj):
    if not isinstance(obj, dict):
        return False
    if obj.get("type") not in {"Polygon", "MultiPolygon"}:
        return False
    coords = obj.get("coordinates")
    return isinstance(coords, list) and len(coords) > 0


def _is_valid_geojson(obj):
    if not isinstance(obj, dict):
        return False
    gtype = obj.get("type")
    if gtype in {"Polygon", "MultiPolygon"}:
        return _is_valid_geojson_geometry(obj)
    if gtype == "Feature":
        return _is_valid_geojson_geometry(obj.get("geometry"))
    if gtype == "FeatureCollection":
        features = obj.get("features")
        return (
            isinstance(features, list)
            and len(features) > 0
            and all(
                isinstance(f, dict)
                and f.get("type") == "Feature"
                and _is_valid_geojson_geometry(f.get("geometry"))
                for f in features
            )
        )
    return False


def _validate_farm_name(raw_name):
    farm_name = (raw_name or '').strip()
    if not farm_name or len(farm_name) > 100:
        return None, "Farm name is required and must be 100 characters or fewer."
    return farm_name, None


def _parse_sowing_date(raw_value):
    if raw_value is None:
        return None, None
    if not isinstance(raw_value, str):
        return None, "Sowing date must be in YYYY-MM-DD format."
    cleaned = raw_value.strip()
    if not cleaned:
        return None, None
    if len(cleaned) != 10:
        return None, "Sowing date must be in YYYY-MM-DD format."
    try:
        parsed = datetime.strptime(cleaned, "%Y-%m-%d").date()
    except ValueError:
        return None, "Sowing date must be in YYYY-MM-DD format."
    today = datetime.now(timezone.utc).date()
    if parsed > today:
        return None, "Sowing date cannot be in the future."
    if (today - parsed).days > 730:
        return None, "Sowing date cannot be older than 2 years (730 days)."
    return parsed, None


@app.route('/add-farm', methods=['POST'])
@login_required # <--- Lock this down!
def add_farm():
    data = request.form
    farm_name, name_error = _validate_farm_name(data.get('farm_name'))
    if name_error:
        return name_error, 400

    crop_type = (data.get('crop_type') or '').strip()
    if crop_type not in _ALLOWED_CROPS:
        return "Invalid crop type.", 400

    sowing_date, sowing_date_error = _parse_sowing_date(data.get('sowing_date'))
    if sowing_date_error:
        return sowing_date_error, 400

    try:
        center_lat = float(data.get('lat', ''))
        center_lon = float(data.get('lon', ''))
    except (TypeError, ValueError):
        return "Valid numeric latitude and longitude are required.", 400

    if not (math.isfinite(center_lat) and math.isfinite(center_lon)):
        return "Latitude and longitude must be finite numbers.", 400
    if not (-90.0 <= center_lat <= 90.0 and -180.0 <= center_lon <= 180.0):
        return "Latitude or longitude is out of range.", 400

    raw_boundary = (data.get('boundary') or '').strip()
    boundary_coords = None
    if raw_boundary:
        try:
            parsed = _parse_bounded_json(raw_boundary, _MAX_BOUNDARY_BYTES, 16)
        except ValueError as e:
            return f"Boundary must be valid GeoJSON: {e}", 400
        if not isinstance(parsed, dict) or parsed.get("type") not in _ALLOWED_GEOJSON_TYPES or not _is_valid_geojson(parsed):
            return "Boundary must be a valid GeoJSON Feature, FeatureCollection, Polygon, or MultiPolygon.", 400
        try:
            boundary_coords = json.dumps(parsed, allow_nan=False)
        except ValueError:
            return "Boundary contains invalid numeric values.", 400

    new_farm = Farm(
        name=farm_name,
        crop_type=crop_type,
        center_lat=center_lat,
        center_lon=center_lon,
        boundary_coords=boundary_coords,
        sowing_date=sowing_date,
        user_id=current_user.id # <--- Assign it to the logged-in user!
    )
    try:
        db.session.add(new_farm)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Add farm DB error: {type(e).__name__}")
        return "Failed to save farm.", 500
    return redirect(url_for('dashboard', farm_id=new_farm.id))


@app.route('/farm/<int:farm_id>/rename', methods=['POST'])
@login_required
def rename_farm(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    new_name, name_error = _validate_farm_name(request.form.get('farm_name'))
    if name_error:
        return name_error, 400
    try:
        farm.name = new_name
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Rename farm DB error: {type(e).__name__}")
        return "Failed to rename farm.", 500
    return redirect(url_for('dashboard', farm_id=farm.id))


@app.route('/farm/<int:farm_id>/sowing-date', methods=['POST'])
@login_required
def update_sowing_date(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    sowing_date, sowing_date_error = _parse_sowing_date(request.form.get('sowing_date'))
    if sowing_date_error:
        return sowing_date_error, 400
    try:
        farm.sowing_date = sowing_date
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Update sowing date DB error: {type(e).__name__}")
        return "Failed to update sowing date.", 500
    return redirect(url_for('dashboard', farm_id=farm.id))

def api_login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated:
            return jsonify({"error": "Authentication required"}), 401
        return view(*args, **kwargs)
    return wrapper


def get_owned_farm_or_404(farm_id):
    # SQLite integer primary keys are signed 64-bit values.
    if not 1 <= farm_id <= 2**63 - 1:
        abort(404)
    return Farm.query.filter_by(id=farm_id, user_id=current_user.id).first_or_404()


def _serialize_satellite_state(poly):
    if not poly:
        return {
            "provider": "agromonitoring",
            "status": "pending",
            "area_ha": None,
            "latest_scene_id": None,
            "last_synced_at": None,
            "last_error": None,
            "cooldown_active": False,
            "observations": [],
        }
    now = datetime.now(timezone.utc)
    cooldown_active = False
    last_synced_iso = None
    if poly.last_synced_at:
        synced_utc = poly.last_synced_at if poly.last_synced_at.tzinfo else poly.last_synced_at.replace(tzinfo=timezone.utc)
        last_synced_iso = synced_utc.isoformat()
        cooldown_active = (now - synced_utc).total_seconds() < satellite_service.SYNC_COOLDOWN_SECONDS
    obs_rows = (
        NdviObservation.query.filter_by(polygon_id=poly.id)
        .order_by(NdviObservation.scene_date.asc())
        .limit(120)
        .all()
    )
    return {
        "provider": poly.provider,
        "status": poly.sync_status,
        "area_ha": poly.area_ha,
        "latest_scene_id": poly.latest_scene_id,
        "last_synced_at": last_synced_iso,
        "last_error": poly.last_error,
        "cooldown_active": cooldown_active,
        "observations": [
            {
                "date": o.scene_date.isoformat(),
                "source": o.source,
                "mean": o.ndvi_mean,
                "median": o.ndvi_median,
                "min": o.ndvi_min,
                "max": o.ndvi_max,
                "cloud_cover_pct": o.cloud_cover_pct,
                "valid_pixel_pct": o.valid_pixel_pct,
            }
            for o in obs_rows
        ],
    }


def _dashboard_ndvi_override(current_farm):
    """Return (satellite_summary, latest_obs_or_none) from SQLite only."""
    if not current_farm:
        return None, None
    poly = SatellitePolygon.query.filter_by(farm_id=current_farm.id, provider='agromonitoring').first()
    summary = _serialize_satellite_state(poly)
    latest_obs = summary["observations"][-1] if summary["observations"] else None
    return summary, latest_obs


@app.route('/dashboard')
@login_required
def dashboard():
    selectors = request.args.getlist('farm_id')
    if selectors:
        if len(selectors) != 1 or not re.fullmatch(r'[0-9]{1,19}', selectors[0]):
            abort(400)
        farm_id = int(selectors[0])
        # SQLite integer primary keys are signed 64-bit values.
        if not 1 <= farm_id <= 2**63 - 1:
            abort(400)
        current_farm = get_owned_farm_or_404(farm_id)
        lat = current_farm.center_lat
        lon = current_farm.center_lon
        crop = current_farm.crop_type
    else:
        try:
            raw_lat = float(request.args.get('lat', '16.3067'))
            raw_lon = float(request.args.get('lon', '80.4365'))
        except (TypeError, ValueError):
            return "Valid numeric latitude and longitude are required.", 400
        if not (math.isfinite(raw_lat) and math.isfinite(raw_lon)):
            return "Latitude and longitude must be finite numbers.", 400
        if not (-90.0 <= raw_lat <= 90.0 and -180.0 <= raw_lon <= 180.0):
            return "Latitude or longitude is out of range.", 400
        lat = round(raw_lat, 3)
        lon = round(raw_lon, 3)
        crop = (request.args.get('crop', 'Wheat') or '').strip()
        if crop not in _ALLOWED_CROPS:
            return "Invalid crop type.", 400
        current_farm = None

    sowing_date_value = (
        current_farm.sowing_date.strftime("%Y-%m-%d")
        if (current_farm and current_farm.sowing_date)
        else ""
    )
    sowing_date_is_default = not bool(sowing_date_value)
    sowing_date_str = sowing_date_value or "2026-01-15"

    # Update this line to include weather_api_key
    engine = CropEchoEngine(lat, lon, crop_type=crop, agro_api_key=AGRO_API_KEY, weather_api_key=WEATHER_API_KEY)
    
    # NEW: Run the weather scan!
    weather_alert = engine.fetch_weather_alerts()
    forecast_alerts = engine.fetch_forecast_alerts()
    # Calculate Growth Stage dynamically
    stage_name, stage_num = engine.get_growth_stage(sowing_date_str) 

    # 3. Handle Telemetry & AI Logic without data cross-contamination
    if current_farm:
        # Fetch the absolute LATEST telemetry point written by your background simulation script
        latest_record = FieldRecord.query.filter_by(farm_id=current_farm.id)\
                                        .order_by(FieldRecord.timestamp.desc())\
                                        .first()
        
        if latest_record:
            # Use the exact state written by the background pipeline (prevents the graph dive)
            profile = CropEchoEngine._CROP_BASELINES.get(crop, CropEchoEngine._CROP_BASELINES["Wheat"])
            sensors = {
                "soil_moisture": latest_record.moisture,
                "nitrogen": profile["n"],
                "phosphorus": profile["p"],
                "potassium": profile["k"],
            }
            ndvi = latest_record.ndvi
            ai_advice = latest_record.advice if latest_record.advice else "System synchronized. Monitoring optimal growth conditions."
        else:
            # Fallback initialization state if a new farm has zero simulator rows yet
            sensors = engine.generate_sensor_data()
            ndvi = engine.get_satellite_mock()
            ai_advice = "Initializing sensor links. Waiting for incoming telemetry..."
            
        # Fetch sequential history for chart rendering
        history = FieldRecord.query.filter_by(farm_id=current_farm.id)\
                                   .order_by(FieldRecord.timestamp.desc())\
                                   .limit(15).all()
    else:
        # Free Explorer Mode: Generates synthetic dynamic calculations on-the-fly
        sensors = engine.generate_sensor_data()
        ndvi = engine.get_satellite_mock()
        history = []
        ai_advice = "Explorer mode displays estimated weather and soil values. Register and select a Wheat, Paddy, or Cotton farm to run Tri-Modal Fusion AI scans."


    satellite_summary, latest_sat_obs = _dashboard_ndvi_override(current_farm)
    ndvi_source = "Simulated Estimate"
    ndvi_date = None
    if latest_sat_obs is not None:
        ndvi = latest_sat_obs["mean"]
        ndvi_source = "Sentinel-2 / AgroMonitoring"
        ndvi_date = latest_sat_obs["date"]

    current_moisture = sensors['soil_moisture']
    engine_yield = engine.predict_yield(current_moisture, ndvi)
    # Keep Wheat-only heuristic WUE aligned with engine_yield
    sustainability = engine.get_sustainability_metrics(engine_yield)
    # Model 5: regional ML yield baseline (DES APY 1997-2023) for Wheat, Paddy & Cotton
    ml_yield = yield_model.predict_regional_yield(crop, lat, lon)
    projected_yield = ml_yield["yield_t_ha"] if (engine_yield == "N/A" and ml_yield) else engine_yield

    
    # Process sequential graph arrays cleanly
    history_data = [r.moisture for r in reversed(history)]
    history_labels = [r.timestamp.strftime("%H:%M:%S") for r in reversed(history)]

    # 4. Render clean unified state
    return render_template('dashboard.html', 
                           sensors=sensors, 
                           ndvi=ndvi, 
                           ndvi_source=ndvi_source,
                           ndvi_date=ndvi_date,
                           satellite_summary=satellite_summary,
                           lat=lat, 
                           lon=lon, 
                           current_crop=crop,
                           ai_advice=ai_advice,
                           history_data=history_data,
                           history_labels=history_labels,
                           farm=current_farm,
                           all_farms=current_user.farms,
                           weather_alert=weather_alert,
                           forecast_alerts=forecast_alerts,
                           sowing_date_value=sowing_date_value,
                           sowing_date_is_default=sowing_date_is_default,
                           projected_yield=projected_yield,
                           ml_yield=ml_yield,
                           fusion_supported=is_crop_disease_model_available(crop),
                           sustainability=sustainability,
                           stage_name=stage_name, 
                           stage_num=stage_num)

@app.route('/disease-check', methods=['GET', 'POST'])
@login_required
def disease_check():
    crop_options = [c for c in ("Wheat", "Paddy", "Cotton") if is_crop_disease_model_available(c)] or ["Wheat"]
    selected_crop = crop_options[0]

    if request.method == 'POST':
        requested_crop = (request.form.get('crop_type') or 'Wheat').strip()
        if requested_crop not in {"Wheat", "Paddy", "Cotton"}:
            return render_template('disease_check.html', result=None, error="Invalid crop selection.", crop_options=crop_options, selected_crop=selected_crop), 400
        if not is_crop_disease_model_available(requested_crop):
            return render_template('disease_check.html', result=None, error=f"Disease model for {requested_crop} is not installed.", crop_options=crop_options, selected_crop=selected_crop), 422
        selected_crop = requested_crop

        file = request.files.get('file')
        if not file or file.filename == '':
            return render_template('disease_check.html', result=None, error="Please select an image file.", crop_options=crop_options, selected_crop=selected_crop), 400
        try:
            filepath, stored_name = _save_validated_image(file, current_user.id)
        except ValueError as e:
            return render_template('disease_check.html', result=None, error=str(e), crop_options=crop_options, selected_crop=selected_crop), 400

        try:
            disease, conf = predict_crop_disease(filepath, selected_crop)
            result_text = f"[{selected_crop}] Identified: {disease.replace('_', ' ').title()} ({conf:.2f}% Confidence)"
        except Exception as e:
            print(f"Disease vision error: {type(e).__name__}")
            _safe_unlink(filepath)
            return render_template(
                'disease_check.html',
                result=None,
                error="Vision model failed to process the image. Please try again.",
                crop_options=crop_options,
                selected_crop=selected_crop,
            ), 502

        return render_template(
            'disease_check.html',
            result=result_text,
            image_url=url_for('serve_uploaded_image', filename=stored_name),
            crop_options=crop_options,
            selected_crop=selected_crop,
        )

    return render_template('disease_check.html', result=None, crop_options=crop_options, selected_crop=selected_crop)

@app.route('/grain-check', methods=['GET', 'POST'])
@login_required
def grain_check():
    recent_scans = (
        GrainScan.query.filter_by(user_id=current_user.id)
        .order_by(GrainScan.created_at.desc(), GrainScan.id.desc())
        .limit(20)
        .all()
    )
    user_farms = current_user.farms

    if request.method == 'POST':
        selected_farm_id = None
        raw_farm_id = (request.form.get('farm_id') or '').strip()
        if raw_farm_id:
            if not re.fullmatch(r'[0-9]{1,19}', raw_farm_id):
                return render_template('grain_check.html', result=None, error="Invalid farm selection.", user_farms=user_farms, recent_scans=recent_scans), 400
            farm_obj = get_owned_farm_or_404(int(raw_farm_id))
            selected_farm_id = farm_obj.id

        file = request.files.get('file')
        if not file or file.filename == '':
            return render_template('grain_check.html', result=None, error="Please select an image file.", user_farms=user_farms, recent_scans=recent_scans), 400
        try:
            filepath, _stored_name = _save_validated_image(file, current_user.id)
        except ValueError as e:
            return render_template('grain_check.html', result=None, error=str(e), user_farms=user_farms, recent_scans=recent_scans), 400

        annotated_name = f"{uuid.uuid4().hex}.jpg"
        annotated_path = os.path.join(_user_upload_dir(current_user.id), annotated_name)

        try:
            detections = predict_wheat_quality(filepath, output_path=annotated_path)

            impurity_report = None
            defect_check = None
            try:
                impurity_report = predict_wheat_impurity(filepath)
            except Exception as imp_err:
                print(f"Grain impurity check error: {type(imp_err).__name__}")
            try:
                defect_check = predict_wheat_defect_cls(filepath)
            except Exception as def_err:
                print(f"Grain defect check error: {type(def_err).__name__}")

            ext_imp = impurity_report["total"] if impurity_report else 0
            report = grain_grading.grade_grain_detections(detections, external_impurity_count=ext_imp)

            try:
                saved = GrainScan(
                    user_id=current_user.id,
                    farm_id=selected_farm_id,
                    image_filename=annotated_name,
                    healthy_count=report["healthy_count"],
                    bad_count=report["bad_count"],
                    impurity_count=report["impurity_count"],
                    total_count=report["total_count"],
                    healthy_pct=report["healthy_pct"],
                    grade=report["grade"],
                )
                db.session.add(saved)
                db.session.commit()
            except Exception as db_err:
                db.session.rollback()
                print(f"Grain scan DB error: {type(db_err).__name__}")
                _safe_unlink(annotated_path)
                return render_template(
                    'grain_check.html',
                    result=None,
                    error="Failed to save grain assessment.",
                    user_farms=user_farms,
                    recent_scans=recent_scans,
                ), 500

            recent_scans = (
                GrainScan.query.filter_by(user_id=current_user.id)
                .order_by(GrainScan.created_at.desc(), GrainScan.id.desc())
                .limit(20)
                .all()
            )
            return render_template(
                'grain_check.html',
                result=report["summary"],
                report=report,
                impurity_report=impurity_report,
                defect_check=defect_check,
                image_url=url_for('serve_uploaded_image', filename=annotated_name),
                user_farms=user_farms,
                recent_scans=recent_scans,
            )
        except Exception as e:
            print(f"Grain vision error: {type(e).__name__}")
            _safe_unlink(annotated_path)
            return render_template(
                'grain_check.html',
                result=None,
                error="Vision model failed to process the image. Please try again.",
                user_farms=user_farms,
                recent_scans=recent_scans,
            ), 502
        finally:
            _safe_unlink(filepath)

    return render_template('grain_check.html', result=None, user_farms=user_farms, recent_scans=recent_scans)


@app.route('/grain-check/<int:scan_id>/delete', methods=['POST'])
@login_required
def delete_grain_scan(scan_id):
    if not 1 <= scan_id <= 2**63 - 1:
        abort(404)
    scan = GrainScan.query.filter_by(id=scan_id, user_id=current_user.id).first_or_404()
    img_name = scan.image_filename
    try:
        db.session.delete(scan)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Grain scan delete error: {type(e).__name__}")
        return "Failed to delete grain scan.", 500
    if _STORED_IMAGE_RE.fullmatch(img_name or ""):
        _safe_unlink(os.path.join(_user_upload_dir(current_user.id), img_name))
    return redirect(url_for('grain_check'))


def sensor_token_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        expected = os.getenv("SENSOR_API_KEY")
        if not expected:
            return jsonify({"error": "Sensor API key not configured"}), 503
        provided = request.headers.get("X-Sensor-Token", "")
        if (
            not provided
            or not isinstance(provided, str)
            or not hmac.compare_digest(expected.encode('utf-8'), provided.encode('utf-8'))
        ):
            return jsonify({"error": "Invalid or missing sensor token"}), 401
        return view(*args, **kwargs)
    return wrapper


def _is_valid_finite_number(value, low, high):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and low <= float(value) <= high
    )


# --- IoT SENSOR LISTENING ENDPOINT ---
@app.route('/api/sensor/upload', methods=['POST'])
@sensor_token_required
def receive_sensor_data():
    raw_body = request.get_data(as_text=True)
    try:
        data = _parse_bounded_json(raw_body, 4096, 2)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not isinstance(data, dict):
        return jsonify({"error": "JSON object payload required"}), 400

    farm_id = data.get('farm_id')
    if not isinstance(farm_id, int) or isinstance(farm_id, bool) or not (1 <= farm_id <= 2**63 - 1):
        return jsonify({"error": "Valid integer farm_id required"}), 400

    moisture = data.get('moisture')
    if not _is_valid_finite_number(moisture, 0.0, 100.0):
        return jsonify({"error": "moisture must be a finite number between 0 and 100"}), 400

    ndvi = data.get('ndvi')
    if not _is_valid_finite_number(ndvi, -1.0, 1.0):
        return jsonify({"error": "ndvi must be a finite number between -1 and 1"}), 400

    # Find the farm to make sure it exists
    farm = db.session.get(Farm, farm_id)
    if not farm:
        return jsonify({"error": "Farm not found"}), 404

    # Save the incoming simulated telemetry to the database
    new_record = FieldRecord(
        farm_id=farm.id,
        moisture=float(moisture),
        ndvi=float(ndvi),
        advice="Simulated IoT Telemetry reading (not a direct physical sensor reading). Refresh dashboard for AI analysis."
    )
    try:
        db.session.add(new_record)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Sensor upload DB error: {type(e).__name__}")
        return jsonify({"error": "Failed to record sensor data"}), 500
    
    return jsonify({"status": "success", "message": f"Recorded data for {farm.name}"}), 200


# --- REAL-TIME POLLING ENDPOINT ---
@app.route('/api/farm/<int:farm_id>/latest')
@api_login_required
def get_latest_sensor_data(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    latest_record = FieldRecord.query.filter_by(farm_id=farm.id).order_by(FieldRecord.timestamp.desc()).first()
    
    if latest_record:
        return jsonify({
            "moisture": latest_record.moisture,
            "time": latest_record.timestamp.strftime("%H:%M:%S")
        })
    return jsonify({"error": "No data"})


# --- SIMULATOR SYNC ENDPOINT ---
# This lets the Python simulator ask the database what farms exist
@app.route('/api/farms/active')
@sensor_token_required
def get_active_farms():
    farms = Farm.query.all()
    # Returns a simple list of IDs: [1, 2, 3]
    return jsonify([f.id for f in farms])

# --- TRUE FUSION AI ENDPOINT (RAG ENABLED) ---
@app.route('/api/farm/<int:farm_id>/fusion-scan', methods=['POST'])
@api_login_required
def fusion_scan(farm_id):
    farm = get_owned_farm_or_404(farm_id)

    if farm.crop_type not in {'Wheat', 'Paddy', 'Cotton'} or not is_crop_disease_model_available(farm.crop_type):
        return jsonify({
            "status": "unsupported_crop",
            "disease": None,
            "confidence": None,
            "advice": f"Leaf disease fusion scanning is not currently available for {farm.crop_type}.",
            "sources": [],
            "validated": False,
        }), 422

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename != '':
        # 1. Validate and save the leaf image privately under the owner's upload dir
        try:
            filepath, _stored_name = _save_validated_image(file, current_user.id)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        try:
            # 2. Run Vision AI (ResNet-50)
            try:
                disease, conf = predict_crop_disease(filepath, farm.crop_type)
                disease_display = disease.replace('_', ' ').title()
                confidence_val = round(float(conf), 2)
            except Exception as e:
                print(f"Vision Error: {type(e).__name__}")
                return jsonify({
                    "status": "vision_error",
                    "disease": None,
                    "confidence": None,
                    "advice": "Vision model failed to analyze the leaf image. No diagnosis was saved.",
                    "sources": [],
                    "validated": False,
                }), 502

            # 3. Pull the latest simulated/recorded telemetry for this farm (do not fabricate values)
            latest_record = FieldRecord.query.filter_by(farm_id=farm.id).order_by(FieldRecord.timestamp.desc()).first()
            moisture = latest_record.moisture if latest_record else None
            ndvi = latest_record.ndvi if latest_record else None

            # 4. RAG-Enabled AI Advice (passes detected disease; distinguishes failure/empty states)
            try:
                rag_result = get_rag_advice(
                    farm_name=farm.name,
                    crop_type=farm.crop_type,
                    moisture=moisture,
                    ndvi=ndvi,
                    disease=disease,
                )
            except Exception as e:
                print(f"RAG Error: {type(e).__name__}")
                rag_result = {
                    "status": "provider_error",
                    "advice": "AI advice provider is currently unavailable. Please review the diagnosis manually.",
                    "sources": [],
                    "validated": False,
                }

            status = rag_result.get("status", "provider_error")
            if status not in {"success", "empty_evidence", "no_store", "provider_error"}:
                status = "provider_error"
            ai_advice = rag_result.get("advice", "AI advice unavailable.")
            sources = rag_result.get("sources", [])
            validated = bool(rag_result.get("validated", False))
            persisted_advice = f"[{status}] {ai_advice}"

            # 5. Persist scan event separately from telemetry in a single atomic commit
            try:
                new_scan = ScanHistory(farm_id=farm.id, disease=disease, advice=persisted_advice)
                db.session.add(new_scan)
                db.session.commit()
            except Exception as e:
                db.session.rollback()
                print(f"Scan persistence error: {type(e).__name__}")
                return jsonify({"error": "Failed to save scan record"}), 500

            return jsonify({
                "status": status,
                "disease": disease_display,
                "confidence": confidence_val,
                "advice": ai_advice,
                "sources": sources,
                "validated": validated,
            })
        finally:
            _safe_unlink(filepath)
        
    return jsonify({"error": "Invalid file"}), 400

@app.route('/api/farm/<int:farm_id>/ndvi')
@api_login_required
def get_farm_ndvi(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    poly = SatellitePolygon.query.filter_by(farm_id=farm.id, provider='agromonitoring').first()
    return jsonify(_serialize_satellite_state(poly)), 200


@app.route('/api/farm/<int:farm_id>/ndvi/sync', methods=['POST'])
@api_login_required
def sync_farm_ndvi(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    if not AGRO_API_KEY:
        return jsonify({"error": "AGRO_API_KEY is not configured.", "status": "error"}), 503

    poly = SatellitePolygon.query.filter_by(farm_id=farm.id, provider='agromonitoring').first()
    if not farm.boundary_coords:
        return jsonify({
            "error": "Draw and save a farm boundary polygon before syncing satellite NDVI.",
            "status": "no_boundary",
        }), 400

    try:
        raw_geo = _parse_bounded_json(farm.boundary_coords, _MAX_BOUNDARY_BYTES, 16)
        feature = satellite_service.extract_polygon_feature(raw_geo)
        area_ha = round(satellite_service.polygon_area_ha(feature), 3)
        geo_hash = satellite_service.geometry_hash(feature)
    except (ValueError, satellite_service.SatelliteError) as e:
        msg = e.message if isinstance(e, satellite_service.SatelliteError) else str(e)
        return jsonify({"error": msg, "status": "error"}), 400

    if not poly:
        poly = SatellitePolygon(
            farm_id=farm.id,
            provider='agromonitoring',
            geometry_hash=geo_hash,
            area_ha=area_ha,
            sync_status='pending',
        )
        db.session.add(poly)

    if area_ha < satellite_service.MIN_AGRO_AREA_HA:
        poly.geometry_hash = geo_hash
        poly.area_ha = area_ha
        poly.sync_status = 'too_small'
        poly.last_error = (
            f"Field area ({area_ha:.2f} ha) is below AgroMonitoring's 1.0 ha minimum. "
            "Smallholder plots will be supported directly in Satellite V2 (CDSE Sentinel Hub)."
        )
        try:
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            print(f"Satellite state save error: {type(e).__name__}")
            return jsonify({"error": "Failed to save satellite status."}), 500
        return jsonify(_serialize_satellite_state(poly)), 422

    if area_ha > satellite_service.MAX_AGRO_AREA_HA:
        return jsonify({
            "error": f"Field area ({area_ha:.1f} ha) exceeds AgroMonitoring's 3000 ha limit.",
            "status": "error",
        }), 422

    geometry_changed = poly.geometry_hash != geo_hash
    now = datetime.now(timezone.utc)
    if not geometry_changed and poly.sync_status == 'ready' and poly.last_synced_at:
        synced_utc = poly.last_synced_at if poly.last_synced_at.tzinfo else poly.last_synced_at.replace(tzinfo=timezone.utc)
        if (now - synced_utc).total_seconds() < satellite_service.SYNC_COOLDOWN_SECONDS:
            return jsonify(_serialize_satellite_state(poly)), 200

    try:
        if not poly.provider_poly_id or geometry_changed:
            reg = satellite_service.register_polygon(farm.name, feature, AGRO_API_KEY)
            poly.provider_poly_id = reg["id"]
            if reg["area_ha"] is not None:
                poly.area_ha = reg["area_ha"]
            else:
                poly.area_ha = area_ha
            poly.geometry_hash = geo_hash
            if geometry_changed and poly.id:
                NdviObservation.query.filter_by(polygon_id=poly.id).delete()
                poly.latest_scene_id = None

        history_rows = satellite_service.fetch_ndvi_history(poly.provider_poly_id, AGRO_API_KEY, days=90, now_utc=now)
        latest_scene = satellite_service.fetch_latest_ndvi_scene_id(poly.provider_poly_id, AGRO_API_KEY, days=90, now_utc=now)

        poly.sync_status = 'ready'
        poly.last_error = None
        poly.last_synced_at = now
        if latest_scene:
            poly.latest_scene_id = latest_scene
        db.session.flush()

        existing = {
            (o.scene_date, o.source): o
            for o in NdviObservation.query.filter_by(polygon_id=poly.id).all()
        }
        for row in history_rows:
            key = (row["scene_date"], row["source"])
            obs = existing.get(key)
            if obs is None:
                obs = NdviObservation(polygon_id=poly.id, scene_date=row["scene_date"], source=row["source"], ndvi_mean=row["ndvi_mean"])
                db.session.add(obs)
                existing[key] = obs
            obs.ndvi_mean = row["ndvi_mean"]
            obs.ndvi_median = row["ndvi_median"]
            obs.ndvi_min = row["ndvi_min"]
            obs.ndvi_max = row["ndvi_max"]
            obs.ndvi_std = row["ndvi_std"]
            obs.cloud_cover_pct = row["cloud_cover_pct"]
            obs.valid_pixel_pct = row["valid_pixel_pct"]
            obs.fetched_at = now

        db.session.commit()
    except satellite_service.SatelliteError as e:
        db.session.rollback()
        poly_retry = SatellitePolygon.query.filter_by(farm_id=farm.id, provider='agromonitoring').first()
        if poly_retry:
            poly_retry.sync_status = 'error'
            poly_retry.last_error = e.message[:250]
            try:
                db.session.commit()
            except Exception:
                db.session.rollback()
        return jsonify({"error": e.message, "status": "error"}), e.status_code
    except Exception as e:
        db.session.rollback()
        print(f"Satellite sync error: {type(e).__name__}")
        return jsonify({"error": "Failed to sync satellite NDVI.", "status": "error"}), 500

    return jsonify(_serialize_satellite_state(poly)), 200


@app.route('/api/farm/<int:farm_id>/ndvi-tile/<image_id>/<int:z>/<int:x>/<int:y>.png')
@api_login_required
def proxy_ndvi_tile(farm_id, image_id, z, x, y):
    farm = get_owned_farm_or_404(farm_id)
    poly = SatellitePolygon.query.filter_by(farm_id=farm.id, provider='agromonitoring').first()
    if not poly or not poly.latest_scene_id or not satellite_service.is_valid_scene_id(image_id):
        abort(404)
    if not hmac.compare_digest(poly.latest_scene_id.encode('utf-8'), image_id.encode('utf-8')):
        abort(404)
    try:
        tile_bytes, ctype = satellite_service.fetch_ndvi_tile_bytes(image_id, z, x, y, AGRO_API_KEY)
    except satellite_service.SatelliteError as e:
        return jsonify({"error": e.message}), e.status_code
    resp = Response(tile_bytes, mimetype=ctype)
    resp.headers['Cache-Control'] = 'private, max-age=86400'
    return resp


def _parse_past_or_today_date(raw_value, label):
    cleaned = (raw_value or '').strip()
    if len(cleaned) != 10:
        return None, f"{label} must be in YYYY-MM-DD format."
    try:
        parsed = datetime.strptime(cleaned, "%Y-%m-%d").date()
    except ValueError:
        return None, f"{label} must be in YYYY-MM-DD format."
    today = datetime.now(timezone.utc).date()
    if parsed > today:
        return None, f"{label} cannot be in the future."
    if (today - parsed).days > 3650:
        return None, f"{label} cannot be older than 10 years."
    return parsed, None


def _parse_bounded_float(raw_value, low, high, label, optional=False):
    cleaned = (raw_value or '').strip()
    if not cleaned:
        if optional:
            return None, None
        return None, f"{label} is required."
    try:
        val = float(cleaned)
    except ValueError:
        return None, f"{label} must be a valid number."
    if not math.isfinite(val) or not (low <= val <= high):
        return None, f"{label} must be between {low} and {high}."
    return val, None


def _compute_peer_wues_for_crop(crop_type):
    """Return anonymous latest-year WUE floats across all farms of a crop."""
    farms = Farm.query.filter_by(crop_type=crop_type).all()
    if len(farms) < sustainability_service.MIN_PEER_COHORT:
        return []
    farm_ids = [f.id for f in farms]
    irr_by_farm = {}
    for row in IrrigationLog.query.filter(IrrigationLog.farm_id.in_(farm_ids)).all():
        irr_by_farm.setdefault(row.farm_id, []).append({"date": row.irrigation_date, "water_m3": row.water_m3, "energy_kwh": row.energy_kwh})
    harv_by_farm = {}
    for row in HarvestRecord.query.filter(HarvestRecord.farm_id.in_(farm_ids)).all():
        harv_by_farm.setdefault(row.farm_id, []).append({"date": row.harvest_date, "yield_tonnes": row.yield_tonnes})
    peer_wues = []
    for fid in farm_ids:
        yearly = sustainability_service.compute_yearly_wue(irr_by_farm.get(fid, []), harv_by_farm.get(fid, []))
        wue_years = [r["wue_kg_per_m3"] for r in yearly if r["wue_kg_per_m3"] is not None]
        if wue_years:
            peer_wues.append(wue_years[-1])
    return peer_wues


@app.route('/farm/<int:farm_id>/sustainability')
@login_required
def farm_sustainability(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    irr_logs = (
        IrrigationLog.query.filter_by(farm_id=farm.id)
        .order_by(IrrigationLog.irrigation_date.desc(), IrrigationLog.id.desc())
        .limit(100)
        .all()
    )
    harv_rows = (
        HarvestRecord.query.filter_by(farm_id=farm.id)
        .order_by(HarvestRecord.harvest_date.desc(), HarvestRecord.id.desc())
        .limit(100)
        .all()
    )
    yearly = sustainability_service.compute_yearly_wue(
        [{"date": r.irrigation_date, "water_m3": r.water_m3, "energy_kwh": r.energy_kwh} for r in irr_logs],
        [{"date": r.harvest_date, "yield_tonnes": r.yield_tonnes} for r in harv_rows],
    )
    wue_rows = [r for r in yearly if r["wue_kg_per_m3"] is not None]
    latest_wue = wue_rows[-1]["wue_kg_per_m3"] if wue_rows else None
    latest_year = wue_rows[-1]["year"] if wue_rows else None

    latest_rec = FieldRecord.query.filter_by(farm_id=farm.id).order_by(FieldRecord.timestamp.desc()).first()
    engine = CropEchoEngine(farm.center_lat, farm.center_lon, crop_type=farm.crop_type, agro_api_key=AGRO_API_KEY, weather_api_key=WEATHER_API_KEY)
    forecast_alerts = engine.fetch_forecast_alerts()
    recommendation = sustainability_service.recommend_irrigation(
        farm.crop_type,
        latest_rec.moisture if latest_rec else None,
        forecast_alerts,
    )
    peer_wues = _compute_peer_wues_for_crop(farm.crop_type)
    benchmark = sustainability_service.compute_peer_benchmark(latest_wue, peer_wues)
    reference_wue = sustainability_service.REFERENCE_WUE_KG_PER_M3.get(farm.crop_type)

    return render_template(
        'sustainability.html',
        farm=farm,
        irrigation_logs=irr_logs,
        harvest_records=harv_rows,
        yearly=yearly,
        latest_wue=latest_wue,
        latest_year=latest_year,
        recommendation=recommendation,
        benchmark=benchmark,
        reference_wue=reference_wue,
        today_iso=datetime.now(timezone.utc).date().isoformat(),
        error=request.args.get('error'),
    )


@app.route('/farm/<int:farm_id>/irrigation', methods=['POST'])
@login_required
def add_irrigation_log(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    irr_date, err = _parse_past_or_today_date(request.form.get('irrigation_date'), "Irrigation date")
    if err:
        return err, 400
    runtime, err = _parse_bounded_float(request.form.get('runtime_minutes'), 1.0, 1440.0, "Pump runtime (minutes)")
    if err:
        return err, 400
    flow, err = _parse_bounded_float(request.form.get('flow_lpm'), 1.0, 10000.0, "Pump flow rate (L/min)")
    if err:
        return err, 400
    energy, err = _parse_bounded_float(request.form.get('energy_kwh'), 0.0, 5000.0, "Energy (kWh)", optional=True)
    if err:
        return err, 400
    note = (request.form.get('note') or '').strip()
    if len(note) > 200:
        return "Note must be 200 characters or fewer.", 400

    water_m3 = sustainability_service.compute_water_m3(runtime, flow)
    entry = IrrigationLog(
        farm_id=farm.id,
        irrigation_date=irr_date,
        runtime_minutes=runtime,
        flow_lpm=flow,
        water_m3=water_m3,
        energy_kwh=energy,
        note=note or None,
    )
    try:
        db.session.add(entry)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Irrigation log error: {type(e).__name__}")
        return "Failed to save irrigation log.", 500
    return redirect(url_for('farm_sustainability', farm_id=farm.id))


@app.route('/farm/<int:farm_id>/irrigation/<int:log_id>/delete', methods=['POST'])
@login_required
def delete_irrigation_log(farm_id, log_id):
    farm = get_owned_farm_or_404(farm_id)
    entry = IrrigationLog.query.filter_by(id=log_id, farm_id=farm.id).first_or_404()
    try:
        db.session.delete(entry)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Irrigation delete error: {type(e).__name__}")
        return "Failed to delete irrigation log.", 500
    return redirect(url_for('farm_sustainability', farm_id=farm.id))


@app.route('/farm/<int:farm_id>/harvest', methods=['POST'])
@login_required
def add_harvest_record(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    harv_date, err = _parse_past_or_today_date(request.form.get('harvest_date'), "Harvest date")
    if err:
        return err, 400
    yield_t, err = _parse_bounded_float(request.form.get('yield_tonnes'), 0.01, 10000.0, "Harvest yield (tonnes)")
    if err:
        return err, 400
    area_ha, err = _parse_bounded_float(request.form.get('area_ha'), 0.01, 10000.0, "Area (ha)", optional=True)
    if err:
        return err, 400
    note = (request.form.get('note') or '').strip()
    if len(note) > 200:
        return "Note must be 200 characters or fewer.", 400

    entry = HarvestRecord(
        farm_id=farm.id,
        harvest_date=harv_date,
        yield_tonnes=yield_t,
        area_ha=area_ha,
        note=note or None,
    )
    try:
        db.session.add(entry)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Harvest record error: {type(e).__name__}")
        return "Failed to save harvest record.", 500
    return redirect(url_for('farm_sustainability', farm_id=farm.id))


@app.route('/farm/<int:farm_id>/harvest/<int:rec_id>/delete', methods=['POST'])
@login_required
def delete_harvest_record(farm_id, rec_id):
    farm = get_owned_farm_or_404(farm_id)
    entry = HarvestRecord.query.filter_by(id=rec_id, farm_id=farm.id).first_or_404()
    try:
        db.session.delete(entry)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Harvest delete error: {type(e).__name__}")
        return "Failed to delete harvest record.", 500
    return redirect(url_for('farm_sustainability', farm_id=farm.id))


@app.route('/farm/<int:farm_id>/registry')
@login_required
def risk_registry(farm_id):
    farm = get_owned_farm_or_404(farm_id)
    # Fetch recent scans for this farm, newest first
    scans = (
        ScanHistory.query.filter_by(farm_id=farm.id)
        .order_by(ScanHistory.timestamp.desc())
        .limit(100)
        .all()
    )
    return render_template('risk_registry.html', farm=farm, scans=scans)


# --- DIRECT FARMER MARKETPLACE MVP ---
_MARKET_NOTICES = {
    "inquiry_sent": "Your inquiry was sent privately to the seller.",
}


@app.route('/marketplace')
def marketplace_index():
    raw_type = (request.args.get('type') or '').strip()
    active_type = raw_type if raw_type in marketplace_service.ALLOWED_LISTING_TYPES else ''
    raw_cat = (request.args.get('category') or '').strip()
    active_category = raw_cat if raw_cat in marketplace_service.ALLOWED_CATEGORIES else ''

    query = MarketListing.query.filter_by(status='active')
    if active_type:
        query = query.filter_by(listing_type=active_type)
    if active_category:
        query = query.filter_by(category=active_category)
    rows = query.order_by(MarketListing.created_at.desc(), MarketListing.id.desc()).limit(100).all()

    seller_ids = {r.seller_id for r in rows}
    sellers = {
        u.id: u.username
        for u in (User.query.filter(User.id.in_(seller_ids)).all() if seller_ids else [])
    }
    scan_ids = {r.grain_scan_id for r in rows if r.grain_scan_id is not None}
    scans = {
        gs.id: gs
        for gs in (GrainScan.query.filter(GrainScan.id.in_(scan_ids)).all() if scan_ids else [])
    }

    listings = []
    for r in rows:
        gs = scans.get(r.grain_scan_id) if r.grain_scan_id is not None else None
        listings.append({
            "id": r.id,
            "seller_id": r.seller_id,
            "seller_name": sellers.get(r.seller_id, "Farmer"),
            "listing_type": r.listing_type,
            "category": r.category,
            "title": r.title,
            "description": r.description,
            "price_inr": r.price_inr,
            "unit": r.unit,
            "quantity": r.quantity,
            "location": r.location,
            "created_at": r.created_at,
            "grain_grade": gs.grade if gs else None,
            "grain_healthy_pct": gs.healthy_pct if gs else None,
        })

    notice_key = (request.args.get('notice') or '').strip()
    notice = _MARKET_NOTICES.get(notice_key)
    return render_template(
        'marketplace.html',
        listings=listings,
        categories=sorted(marketplace_service.ALLOWED_CATEGORIES),
        active_type=active_type,
        active_category=active_category,
        notice=notice,
    )


@app.route('/marketplace/my')
@login_required
def marketplace_my():
    my_listings = (
        MarketListing.query.filter_by(seller_id=current_user.id)
        .order_by(MarketListing.created_at.desc(), MarketListing.id.desc())
        .limit(100)
        .all()
    )
    my_ids = [item.id for item in my_listings]
    incoming_by_listing = {}
    if my_ids:
        incoming = (
            MarketInquiry.query.filter(MarketInquiry.listing_id.in_(my_ids))
            .order_by(MarketInquiry.created_at.desc(), MarketInquiry.id.desc())
            .all()
        )
        for inq in incoming:
            incoming_by_listing.setdefault(inq.listing_id, []).append(inq)

    sent_rows = (
        MarketInquiry.query.filter_by(buyer_id=current_user.id)
        .order_by(MarketInquiry.created_at.desc(), MarketInquiry.id.desc())
        .limit(100)
        .all()
    )
    sent_listing_ids = {s.listing_id for s in sent_rows}
    listing_titles = {
        ml.id: ml.title
        for ml in (MarketListing.query.filter(MarketListing.id.in_(sent_listing_ids)).all() if sent_listing_ids else [])
    }
    sent_inquiries = [
        {
            "created_at": s.created_at,
            "listing_title": listing_titles.get(s.listing_id, "Removed Listing"),
            "message": s.message,
            "contact_info": s.contact_info,
        }
        for s in sent_rows
    ]
    return render_template(
        'marketplace_my.html',
        my_listings=my_listings,
        incoming_by_listing=incoming_by_listing,
        sent_inquiries=sent_inquiries,
    )


@app.route('/marketplace/new', methods=['GET', 'POST'])
@login_required
def marketplace_new():
    user_farms = Farm.query.filter_by(user_id=current_user.id).order_by(Farm.name.asc()).all()
    user_grain_scans = (
        GrainScan.query.filter_by(user_id=current_user.id)
        .order_by(GrainScan.created_at.desc(), GrainScan.id.desc())
        .limit(20)
        .all()
    )
    categories = sorted(marketplace_service.ALLOWED_CATEGORIES)
    units = sorted(marketplace_service.ALLOWED_UNITS)

    if request.method == 'POST':
        cleaned, err = marketplace_service.validate_listing_form(request.form)
        if err:
            return render_template(
                'marketplace_new.html',
                categories=categories,
                units=units,
                user_farms=user_farms,
                user_grain_scans=user_grain_scans,
                error=err,
            ), 400

        selected_farm_id = None
        raw_farm_id = (request.form.get('farm_id') or '').strip()
        if raw_farm_id:
            if not re.fullmatch(r'[0-9]{1,19}', raw_farm_id):
                return render_template(
                    'marketplace_new.html',
                    categories=categories,
                    units=units,
                    user_farms=user_farms,
                    user_grain_scans=user_grain_scans,
                    error="Invalid farm selection.",
                ), 400
            selected_farm_id = get_owned_farm_or_404(int(raw_farm_id)).id

        selected_grain_id = None
        raw_grain_id = (request.form.get('grain_scan_id') or '').strip()
        if raw_grain_id:
            if not re.fullmatch(r'[0-9]{1,19}', raw_grain_id):
                return render_template(
                    'marketplace_new.html',
                    categories=categories,
                    units=units,
                    user_farms=user_farms,
                    user_grain_scans=user_grain_scans,
                    error="Invalid grain scan selection.",
                ), 400
            gs_id = int(raw_grain_id)
            if not 1 <= gs_id <= 2**63 - 1:
                abort(404)
            gs_obj = GrainScan.query.filter_by(id=gs_id, user_id=current_user.id).first_or_404()
            selected_grain_id = gs_obj.id

        listing = MarketListing(
            seller_id=current_user.id,
            farm_id=selected_farm_id,
            grain_scan_id=selected_grain_id,
            listing_type=cleaned["listing_type"],
            category=cleaned["category"],
            title=cleaned["title"],
            description=cleaned["description"],
            price_inr=cleaned["price_inr"],
            unit=cleaned["unit"],
            quantity=cleaned["quantity"],
            location=cleaned["location"],
            status='active',
        )
        try:
            db.session.add(listing)
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            print(f"Marketplace create error: {type(e).__name__}")
            return render_template(
                'marketplace_new.html',
                categories=categories,
                units=units,
                user_farms=user_farms,
                user_grain_scans=user_grain_scans,
                error="Failed to publish listing.",
            ), 500
        return redirect(url_for('marketplace_my'))

    return render_template(
        'marketplace_new.html',
        categories=categories,
        units=units,
        user_farms=user_farms,
        user_grain_scans=user_grain_scans,
    )


@app.route('/marketplace/<int:listing_id>/inquire', methods=['POST'])
@login_required
def marketplace_inquire(listing_id):
    if not 1 <= listing_id <= 2**63 - 1:
        abort(404)
    listing = MarketListing.query.filter_by(id=listing_id, status='active').first_or_404()
    if listing.seller_id == current_user.id:
        return "You cannot send an inquiry to your own listing.", 400
    cleaned, err = marketplace_service.validate_inquiry_form(request.form)
    if err:
        return err, 400
    inquiry = MarketInquiry(
        listing_id=listing.id,
        buyer_id=current_user.id,
        message=cleaned["message"],
        contact_info=cleaned["contact_info"],
    )
    try:
        db.session.add(inquiry)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Marketplace inquiry error: {type(e).__name__}")
        return "Failed to send inquiry.", 500
    return redirect(url_for('marketplace_index', notice='inquiry_sent'))


@app.route('/marketplace/<int:listing_id>/toggle-status', methods=['POST'])
@login_required
def marketplace_toggle_status(listing_id):
    if not 1 <= listing_id <= 2**63 - 1:
        abort(404)
    listing = MarketListing.query.filter_by(id=listing_id, seller_id=current_user.id).first_or_404()
    listing.status = 'closed' if listing.status == 'active' else 'active'
    try:
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Marketplace toggle error: {type(e).__name__}")
        return "Failed to update listing status.", 500
    return redirect(url_for('marketplace_my'))


@app.route('/marketplace/<int:listing_id>/delete', methods=['POST'])
@login_required
def marketplace_delete(listing_id):
    if not 1 <= listing_id <= 2**63 - 1:
        abort(404)
    listing = MarketListing.query.filter_by(id=listing_id, seller_id=current_user.id).first_or_404()
    try:
        db.session.delete(listing)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"Marketplace delete error: {type(e).__name__}")
        return "Failed to delete listing.", 500
    return redirect(url_for('marketplace_my'))


if __name__ == '__main__':
    init_db()
    app.run(debug=os.getenv("FLASK_DEBUG") == "1")
 