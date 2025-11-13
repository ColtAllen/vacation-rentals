-- Staging model: Clean and standardize raw listings data

{{
    config(
        materialized='view',
        tags=['staging', 'listings']
    )
}}

with raw_listings as (
    select * from {{ source('raw', 'listings') }}
),

cleaned as (
    select
        -- Primary key
        id as listing_id,

        -- Host information
        host_id,

        -- Location
        name as listing_name,
        neighborhood,
        latitude,
        longitude,

        -- Property details
        room_type,
        property_type,

        -- Pricing (clean $ and convert to numeric)
        cast(
            replace(replace(price, '$', ''), ',', '') as double
        ) as price_per_night,

        -- Availability
        minimum_nights,
        number_of_reviews,
        coalesce(reviews_per_month, 0.0) as reviews_per_month,
        availability_365,

        -- Geometry (for spatial queries)
        st_point(longitude, latitude) as geom

    from raw_listings

    -- Data quality filters
    where true
        and latitude is not null
        and longitude is not null
        and latitude between 47.0 and 49.0  -- Approximate Munich bounds
        and longitude between 11.0 and 12.0
        and price is not null
        and cast(
            replace(replace(price, '$', ''), ',', '') as double
        ) > 0
        and number_of_reviews >= {{ var('min_reviews', 5) }}
)

select * from cleaned
