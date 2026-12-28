"""Pure validation helpers for CropEcho Marketplace MVP (direct connect only)."""
import math

ALLOWED_LISTING_TYPES = {
    "sell_harvest": "Harvest for Sale",
    "sell_input": "Farm Input",
}

ALLOWED_CATEGORIES = {
    "Wheat",
    "Paddy",
    "Cotton",
    "Seeds",
    "Pesticides",
    "Fertilizers",
    "Equipment",
    "Other",
}

ALLOWED_UNITS = {
    "quintal",
    "kg",
    "tonne",
    "bag",
    "litre",
    "unit",
}


def _parse_positive_float(raw_val, low, high, label):
    cleaned = (raw_val or "").strip()
    if not cleaned:
        return None, f"{label} is required."
    try:
        num = float(cleaned)
    except ValueError:
        return None, f"{label} must be a valid number."
    if not math.isfinite(num) or not (low <= num <= high):
        return None, f"{label} must be between {low} and {high}."
    return round(num, 2), None


def validate_listing_form(form_data):
    """Validate listing creation fields and return (cleaned_dict, error_str)."""
    listing_type = (form_data.get("listing_type") or "").strip()
    if listing_type not in ALLOWED_LISTING_TYPES:
        return None, "Listing type must be sell_harvest or sell_input."

    category = (form_data.get("category") or "").strip()
    if category not in ALLOWED_CATEGORIES:
        return None, "Invalid category selected."

    title = (form_data.get("title") or "").strip()
    if not (3 <= len(title) <= 100):
        return None, "Title must be between 3 and 100 characters."

    description = (form_data.get("description") or "").strip()
    if len(description) > 1000:
        return None, "Description must be 1000 characters or fewer."

    price_inr, err = _parse_positive_float(form_data.get("price_inr"), 1.0, 10_000_000.0, "Price (INR)")
    if err:
        return None, err

    unit = (form_data.get("unit") or "").strip().lower()
    if unit not in ALLOWED_UNITS:
        return None, "Invalid unit selected."

    quantity, err = _parse_positive_float(form_data.get("quantity"), 0.01, 1_000_000.0, "Quantity")
    if err:
        return None, err

    location = (form_data.get("location") or "").strip()
    if not (2 <= len(location) <= 100):
        return None, "Location must be between 2 and 100 characters."

    return {
        "listing_type": listing_type,
        "category": category,
        "title": title,
        "description": description or None,
        "price_inr": price_inr,
        "unit": unit,
        "quantity": quantity,
        "location": location,
    }, None


def validate_inquiry_form(form_data):
    """Validate buyer inquiry fields and return (cleaned_dict, error_str)."""
    message = (form_data.get("message") or "").strip()
    if not (5 <= len(message) <= 500):
        return None, "Inquiry message must be between 5 and 500 characters."

    contact_info = (form_data.get("contact_info") or "").strip()
    if not (5 <= len(contact_info) <= 120):
        return None, "Contact info (phone or email) must be between 5 and 120 characters."

    return {"message": message, "contact_info": contact_info}, None
