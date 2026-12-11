"""Cleaning, standardization, and quality checks for the e-commerce dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "order_id",
    "order_date",
    "customer_age",
    "city",
    "category",
    "quantity",
    "unit_price",
    "payment_method",
    "delivery_days",
    "rating",
]

EXPECTED_TYPES = {
    "order_id": "Müsbət tam ədəd",
    "order_date": "Tarix (YYYY-MM-DD)",
    "customer_age": "Ədədi yaş (18–100)",
    "city": "Standart şəhər adı",
    "category": "Standart kateqoriya",
    "quantity": "Müsbət ədədi miqdar",
    "unit_price": "Müsbət AZN qiyməti",
    "payment_method": "Standart ödəniş üsulu",
    "delivery_days": "Müsbət / sıfır gün sayı",
    "rating": "Reytinq (1–5)",
    "revenue": "Hesablanmış AZN gəliri",
    "year": "Tarixdən çıxarılan il",
    "month": "Tarixdən çıxarılan ay",
    "year_month": "YYYY-MM dövrü",
    "region_type": "Bakı / region",
    "age_group": "Qeyri-kəsişən yaş qrupu",
}

CITY_MAP = {
    "baku": "Bakı",
    "baki": "Bakı",
    "bakü": "Bakı",
    "bakı": "Bakı",
    "ganja": "Gəncə",
    "gence": "Gəncə",
    "gəncə": "Gəncə",
    "sumgait": "Sumqayıt",
    "sumqayit": "Sumqayıt",
    "sumqayıt": "Sumqayıt",
    "mingachevir": "Mingəçevir",
    "mingecevir": "Mingəçevir",
    "mingəçevir": "Mingəçevir",
    "shaki": "Şəki",
    "sheki": "Şəki",
    "şəki": "Şəki",
    "lankaran": "Lənkəran",
    "lenkeran": "Lənkəran",
    "lənkəran": "Lənkəran",
    "shirvan": "Şirvan",
    "şirvan": "Şirvan",
    "quba": "Quba",
    "unknown": "Naməlum",
}

CATEGORY_MAP = {
    "electronics": "Electronics",
    "clothing": "Clothing",
    "home & kitchen": "Home & Kitchen",
    "home and kitchen": "Home & Kitchen",
    "home_kitchen": "Home & Kitchen",
    "home-kitchen": "Home & Kitchen",
    "beauty": "Beauty",
    "sports": "Sports",
    "books": "Books",
    "grocery": "Grocery",
}

PAYMENT_MAP = {
    "card": "Card",
    "cash on delivery": "Cash on Delivery",
    "cash_on_delivery": "Cash on Delivery",
    "cash": "Cash on Delivery",
    "cod": "Cash on Delivery",
    "online transfer": "Online Transfer",
    "online_transfer": "Online Transfer",
    "wallet": "Wallet",
}

NUMERIC_COLUMNS = [
    "order_id",
    "customer_age",
    "quantity",
    "unit_price",
    "delivery_days",
    "rating",
]


def _as_numeric(series: pd.Series) -> pd.Series:
    """Parse numeric values, accepting either decimal comma or decimal point."""

    def parse_one(value: Any) -> Any:
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, float, np.number)):
            return value
        text = str(value).strip().replace("\u00a0", "").replace(" ", "")
        if not text:
            return np.nan
        if "," in text and "." in text:
            # A comma before a decimal point is treated as a thousands mark.
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
        return pd.to_numeric(text, errors="coerce")

    return pd.to_numeric(series.map(parse_one), errors="coerce")


def _clean_text(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()
    return values.mask(values.eq(""), pd.NA)


def _canonical(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    values = _clean_text(series)
    lowered = values.str.casefold()
    canonical = lowered.map(mapping)
    # Keep an unfamiliar but present label visible, with consistent title case.
    fallback = values.str.replace(r"\s+", " ", regex=True).str.title()
    return canonical.fillna(fallback).astype("string")


def prepare_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a standardized copy; preserve missing delivery and rating values."""

    frame = raw.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Məcburi sütunlar tapılmadı: " + ", ".join(missing))

    # Remove only exact repeated records. A repeated order_id with different
    # values remains visible for review because choosing a winning row is unsafe.
    frame = frame.drop_duplicates(keep="first").copy()

    frame["order_date"] = pd.to_datetime(
        _clean_text(frame["order_date"]), format="mixed", dayfirst=True, errors="coerce"
    )
    for column in NUMERIC_COLUMNS:
        frame[column] = _as_numeric(frame[column])

    frame["city"] = _canonical(frame["city"], CITY_MAP)
    frame["category"] = _canonical(frame["category"], CATEGORY_MAP)
    frame["payment_method"] = _canonical(frame["payment_method"], PAYMENT_MAP)

    # A row without a usable key or date cannot be counted or placed in the
    # dashboard's required date range, so exclude it from the analytical file.
    frame = frame.loc[
        frame["order_id"].notna()
        & frame["order_id"].gt(0)
        & frame["order_date"].notna()
    ].copy()

    # Remove only values that cannot be true under the field's definition.
    frame.loc[~frame["customer_age"].between(18, 100), "customer_age"] = np.nan
    frame.loc[frame["quantity"] <= 0, "quantity"] = np.nan
    frame.loc[frame["unit_price"] <= 0, "unit_price"] = np.nan
    frame.loc[frame["delivery_days"] < 0, "delivery_days"] = np.nan
    frame.loc[~frame["rating"].between(1, 5), "rating"] = np.nan

    # Fill only fields needed to calculate sales. The median limits the effect
    # of skewed prices; delivery and rating are left blank rather than invented.
    if frame["customer_age"].notna().any():
        frame["customer_age"] = frame["customer_age"].fillna(frame["customer_age"].median())
    if frame["quantity"].notna().any():
        frame["quantity"] = frame["quantity"].fillna(frame["quantity"].median())
    if frame["unit_price"].notna().any():
        category_medians = frame.groupby("category", dropna=False)["unit_price"].transform("median")
        frame["unit_price"] = frame["unit_price"].fillna(category_medians)
        frame["unit_price"] = frame["unit_price"].fillna(frame["unit_price"].median())

    frame["revenue"] = frame["quantity"] * frame["unit_price"]
    frame["year"] = frame["order_date"].dt.year.astype("Int64")
    frame["month"] = frame["order_date"].dt.month.astype("Int64")
    frame["year_month"] = frame["order_date"].dt.strftime("%Y-%m").astype("string")
    frame["region_type"] = np.where(frame["city"].eq("Bakı"), "Bakı", "Regionlar")

    # 50 cannot belong to both groups: use 36–50 and 51+ as disjoint intervals.
    age_labels = ["18–25", "26–35", "36–50", "51+"]
    frame["age_group"] = pd.cut(
        frame["customer_age"],
        bins=[17, 25, 35, 50, 100],
        labels=age_labels,
        include_lowest=True,
    ).astype("string")

    return frame


def quality_audit(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Summarize source-file type, missing-value, validity, and outlier issues."""

    frame = raw.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    duplicates = int(frame.duplicated().sum())
    order_id_duplicates = (
        int(frame["order_id"].duplicated(keep=False).sum())
        if "order_id" in frame.columns
        else 0
    )
    exact_duplicate_rows = int(frame.duplicated().sum())

    date_values = (
        pd.to_datetime(_clean_text(frame["order_date"]), format="mixed", dayfirst=True, errors="coerce")
        if "order_date" in frame.columns
        else pd.Series(pd.NaT, index=frame.index)
    )

    invalid: dict[str, int] = {}
    numeric_cache: dict[str, pd.Series] = {}
    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            numeric_cache[column] = _as_numeric(frame[column])

    def source_present(column: str) -> pd.Series:
        present = frame[column].notna()
        if pd.api.types.is_object_dtype(frame[column]) or pd.api.types.is_string_dtype(frame[column]):
            present &= frame[column].astype("string").str.strip().ne("")
        return present

    if "order_date" in frame.columns:
        invalid["order_date"] = int((source_present("order_date") & date_values.isna()).sum())
    if "order_id" in numeric_cache:
        present = source_present("order_id")
        invalid["order_id"] = int((present & (numeric_cache["order_id"].isna() | (numeric_cache["order_id"] <= 0))).sum())
    if "customer_age" in numeric_cache:
        present = source_present("customer_age")
        invalid["customer_age"] = int((present & (numeric_cache["customer_age"].isna() | ~numeric_cache["customer_age"].between(18, 100))).sum())
    if "quantity" in numeric_cache:
        present = source_present("quantity")
        invalid["quantity"] = int((present & (numeric_cache["quantity"].isna() | (numeric_cache["quantity"] <= 0))).sum())
    if "unit_price" in numeric_cache:
        present = source_present("unit_price")
        invalid["unit_price"] = int((present & (numeric_cache["unit_price"].isna() | (numeric_cache["unit_price"] <= 0))).sum())
    if "delivery_days" in numeric_cache:
        present = source_present("delivery_days")
        invalid["delivery_days"] = int((present & (numeric_cache["delivery_days"].isna() | (numeric_cache["delivery_days"] < 0))).sum())
    if "rating" in numeric_cache:
        present = source_present("rating")
        invalid["rating"] = int((present & (numeric_cache["rating"].isna() | ~numeric_cache["rating"].between(1, 5))).sum())

    if "year" in frame.columns:
        saved_year = _as_numeric(frame["year"])
        expected_year = date_values.dt.year
        present = source_present("year")
        invalid["year"] = int((present & (saved_year.isna() | saved_year.ne(expected_year))).fillna(False).sum())
    if "month" in frame.columns:
        saved_month = _as_numeric(frame["month"])
        expected_month = date_values.dt.month
        present = source_present("month")
        invalid["month"] = int((present & (saved_month.isna() | saved_month.ne(expected_month))).fillna(False).sum())
    if "year_month" in frame.columns:
        saved_period = _clean_text(frame["year_month"]).astype("string")
        expected_period = date_values.dt.strftime("%Y-%m").astype("string")
        present = source_present("year_month")
        invalid["year_month"] = int((present & (saved_period.ne(expected_period))).fillna(False).sum())
    if "region_type" in frame.columns and "city" in frame.columns:
        city_values = _canonical(frame["city"], CITY_MAP)
        expected_region = pd.Series(np.where(city_values.eq("Bakı"), "Bakı", "Regionlar"), index=frame.index, dtype="string")
        saved_region = _clean_text(frame["region_type"]).str.casefold().replace({"baku": "Bakı", "regions": "Regionlar", "region": "Regionlar", "baki": "Bakı", "bakı": "Bakı"})
        present = source_present("region_type")
        invalid["region_type"] = int((present & saved_region.ne(expected_region)).fillna(False).sum())
    if "age_group" in frame.columns and "customer_age" in numeric_cache:
        age_values = numeric_cache["customer_age"]
        expected_age_group = pd.cut(age_values, bins=[17, 25, 35, 50, 100], labels=["18-25", "26-35", "36-50", "51+"], include_lowest=True).astype("string")
        saved_age_group = _clean_text(frame["age_group"]).str.replace("–", "-", regex=False).str.replace(" ", "", regex=False)
        present = source_present("age_group")
        invalid["age_group"] = int((present & saved_age_group.ne(expected_age_group)).fillna(False).sum())

    if {"quantity", "unit_price", "revenue"}.issubset(frame.columns):
        qty = _as_numeric(frame["quantity"])
        price = _as_numeric(frame["unit_price"])
        saved_revenue = _as_numeric(frame["revenue"])
        calculated = qty * price
        invalid["revenue"] = int(
            (saved_revenue - calculated).abs().gt(0.01).fillna(False).sum()
        )

    outlier_counts: dict[str, int] = {}
    for column in ["quantity", "unit_price", "delivery_days"]:
        if column not in numeric_cache:
            continue
        values = numeric_cache[column].dropna()
        if len(values) < 4:
            outlier_counts[column] = 0
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        upper = q3 + 3 * (q3 - q1)
        outlier_counts[column] = int((values > upper).sum())

    rows: list[dict[str, Any]] = []
    all_columns = list(dict.fromkeys([*EXPECTED_TYPES.keys(), *frame.columns]))
    for column in all_columns:
        exists = column in frame.columns
        expected = EXPECTED_TYPES.get(column, "Mətn / kateqoriya")
        if not exists:
            rows.append(
                {
                    "Sütun": column,
                    "Gözlənilən tip": expected,
                    "Mənbədəki tip": "—",
                    "Boş": "—",
                    "Tip yoxlaması": "Sütun yoxdur",
                    "Etibarsız": "—",
                    "Ekstremal": "—",
                    "Qeyd": "Mənbədə bu sütun yoxdur.",
                }
            )
            continue

        series = frame[column]
        missing_mask = series.isna()
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            missing_mask |= series.astype("string").str.strip().eq("").fillna(False)
        missing_count = int(missing_mask.sum())
        if column == "order_date":
            type_status = "Tarixə çevriləcək" if not pd.api.types.is_datetime64_any_dtype(series) else "Uyğundur"
        elif column in NUMERIC_COLUMNS or column in {"revenue", "year", "month"}:
            type_status = "Ədədi tipə çevriləcək" if not pd.api.types.is_numeric_dtype(series) else "Uyğundur"
        else:
            type_status = "Mətn standartlaşdırılacaq" if pd.api.types.is_object_dtype(series) else "Uyğundur"

        invalid_count = invalid.get(column, 0)
        outlier_count = outlier_counts.get(column, 0)
        note = ""
        if column == "order_id":
            note = f"Tam təkrar sətirlər: {duplicates:,}; təkrarlanan ID sətirləri: {order_id_duplicates:,}."
        elif column == "delivery_days" and missing_count:
            note = "Boş çatdırılma məlum deyil; çatdırılma təhlilindən çıxarılır."
        elif column == "rating" and missing_count:
            note = "Boş reytinq məlum deyil; reytinq təhlilindən çıxarılır."
        elif outlier_count:
            note = "Ekstremal göstəricilər baxış üçün saxlanır, avtomatik silinmir."
        elif column in {"city", "category", "payment_method", "unit_price"}:
            note = "Dəyərlər standart formata çevrilir."

        rows.append(
            {
                "Sütun": column,
                "Gözlənilən tip": expected,
                "Mənbədəki tip": str(series.dtype),
                "Boş": missing_count,
                "Tip yoxlaması": type_status,
                "Etibarsız": invalid_count,
                "Ekstremal": outlier_count,
                "Qeyd": note,
            }
        )

    summary = {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "missing_cells": int(
            sum(
                (frame[column].isna() | frame[column].astype("string").str.strip().eq("").fillna(False)).sum()
                if pd.api.types.is_object_dtype(frame[column]) or pd.api.types.is_string_dtype(frame[column])
                else frame[column].isna().sum()
                for column in frame.columns
            )
        ),
        "duplicate_rows": exact_duplicate_rows,
        "duplicate_order_ids": order_id_duplicates,
        "invalid_values": int(sum(invalid.values())),
        "outlier_flags": int(sum(outlier_counts.values())),
    }
    return pd.DataFrame(rows), summary

