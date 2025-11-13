-- Export training data to Parquet

{{
    config(
        materialized='external',
        location='/data/features/train.parquet',
        format='parquet',
        tags=['exports', 'ml', 'train']
    )
}}

select
    search_id,
    booking_id,
    user_id,

    -- Features
    search_latitude,
    search_longitude,
    search_year,
    search_month,
    search_dayofweek,
    is_weekend,
    is_summer,
    preferred_room_type,
    preferred_property_type,
    price_per_night,
    booked_neighborhood,
    neighborhood_listing_count,
    neighborhood_avg_price,
    neighborhood_median_price,

    -- Targets
    target_lat,
    target_lon,
    search_booking_distance_km

from {{ ref('fct_features') }}
where split = 'train'
