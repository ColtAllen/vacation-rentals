-- Generate synthetic booking data from reviews
-- Assumes each review represents a booking

{{
    config(
        materialized='table',
        tags=['features', 'bookings']
    )
}}

with reviews as (
    select * from {{ ref('stg_reviews') }}
),

listings as (
    select * from {{ ref('stg_listings') }}
),

bookings as (
    select
        -- Generate unique booking ID
        {{ dbt_utils.generate_surrogate_key([
            'r.listing_id',
            'r.reviewer_id',
            'r.review_date'
        ]) }} as booking_id,

        -- Foreign keys
        r.listing_id,
        r.reviewer_id as user_id,

        -- Booking details
        r.review_date as booking_date,
        r.review_year,
        r.review_month,
        r.review_dayofweek,

        -- Location (join from listings)
        l.latitude as booked_latitude,
        l.longitude as booked_longitude,
        l.neighborhood as booked_neighborhood,
        l.price_per_night,
        l.room_type,
        l.property_type,

        -- Geometry
        l.geom as booked_geom

    from reviews r
    inner join listings l
        on r.listing_id = l.listing_id
)

select * from bookings
