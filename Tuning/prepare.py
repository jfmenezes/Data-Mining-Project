"""Preprocessing for the five final features and the recency-based hierarchy benchmark."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def prepare(path):
    df = pd.read_csv(path, sep=";")
    # Fully duplicated rows, then members registered twice under different ids
    df = df.drop_duplicates()
    df = df[~df.drop(columns='member_id').duplicated(keep='first')].reset_index(drop=True)

    gender_dict = {
        'F': 'female',
        'M': 'male',                #fixing gender labels
        'O': 'Other'
                   }

    df['gender'] = df['gender'].replace(gender_dict)

    df['gender'] = df['gender'].str.lower()

    df['gender'] = df['gender'].str.strip()

    industry_dict = {
        'realestate': 'real estate',
        'it': 'information technology',
        'tech': 'information technology'
    }

    s = (
        df['industry']
        .astype('string')
        .str.strip()
        .str.lower()
        .str.replace('/', ' & ', regex=False)
        .str.replace(r'\band\b', '&', regex=True)
        .str.replace(r'[-_]', ' ', regex=True)
        .str.replace(r'\s*&\s*', ' & ', regex=True)
        .str.replace(r'\s+', ' ', regex=True)
        .str.strip()
    )

    df['industry'] = s.replace(industry_dict)
    country_dict = {
        'portucal': 'portugal',
        'pt': 'portugal',
        'de': 'germany',
        'deutschland': 'germany',
        'uk': 'united kingdom',
        'u.k.': 'united kingdom',
        'gb': 'united kingdom',
        'ie': 'ireland',
        'es': 'spain',
        'españa': 'spain',
        'espana': 'spain',
        'fr': 'france',
        'nl': 'netherlands',
        'the netherlands': 'netherlands',
        'holland': 'netherlands'
    }

    # Standardize spelling/case first so that all variants can be mapped consistently.
    df['country'] = (
        df['country']
        .astype('string')
        .str.strip()
        .str.lower()
        .replace(country_dict)
    )

    date_columns = ['membership_start', 'membership_end', 'last_badge_swipe']

    def parse_mixed_dates(series):
        iso = pd.to_datetime(series, format='%Y-%m-%d', errors='coerce')
        european = pd.to_datetime(series, format='%d/%m/%Y', errors='coerce')
        return iso.fillna(european)

    for col in date_columns:
        df[col] = parse_mixed_dates(df[col])

    # 1970-01-01 is the placeholder for "no end date yet": these members are still ACTIVE.
    active_placeholder = df['membership_end'] == pd.Timestamp('1970-01-01')
    df.loc[active_placeholder, 'membership_end'] = pd.NaT
    df['is_active'] = active_placeholder.astype(bool)

    df['plan_tier'] = df['plan_tier'].str.lower()

    df['plan_tier'] = df['plan_tier'].str.replace('_', ' ')

    plan_tier_dict = {
        'fulltime': 'full time',
        'hotdesk': 'hot desk',
        'privateoffice': 'private office',
        'dedicateddesk': 'dedicated desk'
    }

    df['plan_tier'] = df['plan_tier'].replace(plan_tier_dict)

    df['uses_print'] = df['uses_print'].astype(bool)
    df['lifetime_value'] = (
        df['lifetime_value']
        .str.replace('€', '', regex=False) # removing '€' and ',' to convert to float for metrics
        .str.replace(',', '', regex=False)
        .str.strip()
        .astype(float)
    )
    df = df.loc[~df.drop(columns='member_id').duplicated()].reset_index(drop=True)
    assert df.member_id.is_unique
    ref = pd.Timestamp('2024-01-01')
    end = df.membership_end.fillna(ref)
    months = (end - df.membership_start).dt.days / 30.44
    months = months.where(months >= 0)
    ltv = df.lifetime_value.where(df.lifetime_value >= 0)
    weekly = df.avg_weekly_visits.where(df.avg_weekly_visits >= 0)
    days = df.plan_days_per_week.where(df.plan_days_per_week.between(1, 7))
    swipe = df.last_badge_swipe
    invalid = (swipe < df.membership_start) | (swipe > end) | (swipe > ref)
    gap = df.days_since_last_visit.mask(df.days_since_last_visit.eq(999), (end - swipe).dt.days)
    gap = gap.mask(invalid | gap.lt(0))
    services = ['meeting_rooms', 'event_space', 'guest_passes', 'print', 'mail_handling',
                'phone_booths', 'day_passes', 'storage']
    raw = pd.DataFrame({
        'addons': df[['uses_' + name for name in services]].astype(int).sum(axis=1),
        'monthly': ltv / months.clip(lower=1),
        'per_visit': ltv / df.total_visits.where(df.total_visits > 0),
        'usage': weekly / days,
        'tenure': months,
        'recency': gap / (7 / weekly.where(weekly > 0)),
    })
    model = raw.copy()
    for col in ['monthly', 'per_visit']:
        tier = df.plan_tier
        medians = raw[col].groupby(tier).median()
        estimates = tier.fillna('private office').map(medians)
        estimates.loc[tier.isna() & days.eq(5)] = raw.loc[days.eq(5) & tier.notna(), col].median()
        filled = raw[col].fillna(estimates).fillna(raw[col].median())
        model[col] = np.log1p(filled.clip(*raw[col].quantile([.01, .99])).mask(filled.eq(0), 0))
    for col in ['usage', 'tenure', 'recency']:
        model[col] = raw[col].fillna(raw[col].median())
    model['usage'] = model.usage.clip(upper=1)
    model['recency'] = model.recency.clip(upper=raw.recency.quantile(.99))
    raw['model_monthly'] = np.expm1(model.monthly)
    raw['model_usage'] = model.usage
    raw['active'] = df.is_active
    raw['eligible'] = raw.active & raw.monthly.gt(0)
    raw['basis'] = raw.monthly.clip(upper=raw.monthly.quantile(.99)).where(raw.eligible, 0)
    raw['member_id'] = df.member_id
    return raw, StandardScaler().fit_transform(model)
