-- Staging model: Clean and standardize raw reviews data

{{
    config(
        materialized='view',
        tags=['staging', 'reviews']
    )
}}

with raw_reviews as (
    select * from {{ source('raw', 'reviews') }}
),

cleaned as (
    select
        listing_id,
        reviewer_id,
        strptime(date, '%Y-%m-%d') as review_date,
        date_part('year', strptime(date, '%Y-%m-%d')) as review_year,
        date_part('month', strptime(date, '%Y-%m-%d')) as review_month,
        date_part('dayofweek', strptime(date, '%Y-%m-%d')) as review_dayofweek

    from raw_reviews

    -- Data quality filters
    where true
        and listing_id is not null
        and reviewer_id is not null
        and date is not null
        and strptime(date, '%Y-%m-%d') >= '2020-01-01'::date
)

select * from cleaned
