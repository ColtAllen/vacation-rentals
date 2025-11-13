-- Generate synthetic search queries
-- Each booking is preceded by a search with spatial variation

{{
    config(
        materialized='table',
        tags=['features', 'searches']
    )
}}

with bookings as (
    select * from {{ ref('fct_bookings') }}
),

searches as (
    select
        -- Generate unique search ID
        {{ dbt_utils.generate_surrogate_key([
            'booking_id',
            '''search'''
        ]) }} as search_id,

        booking_id,
        listing_id,
        user_id,

        -- Search context
        booking_date as search_date,
        review_year as search_year,
        review_month as search_month,
        review_dayofweek as search_dayofweek,

        -- Add noise to search location (simulate imprecise search)
        -- Random offset within ~2km radius
        booked_latitude + (random() * 0.02 - 0.01) as search_latitude,
        booked_longitude + (random() * 0.02 - 0.01) as search_longitude,

        -- Actual booking location (ground truth)
        booked_latitude,
        booked_longitude,
        booked_neighborhood,

        -- User preferences (from booking)
        room_type as preferred_room_type,
        property_type as preferred_property_type,
        price_per_night,

        -- Geometry
        st_point(
            booked_longitude + (random() * 0.02 - 0.01),
            booked_latitude + (random() * 0.02 - 0.01)
        ) as search_geom,
        booked_geom

    from bookings
)

select * from searches
