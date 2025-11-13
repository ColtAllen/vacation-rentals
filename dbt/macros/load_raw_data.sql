-- Macro to load raw CSV files into DuckDB

{% macro load_raw_listings(csv_path) %}

create or replace table {{ source('raw', 'listings') }} as
select * from read_csv_auto(
    '{{ csv_path }}',
    compression='gzip',
    header=true,
    nullstr='',
    ignore_errors=true
)

{% endmacro %}

{% macro load_raw_reviews(csv_path) %}

create or replace table {{ source('raw', 'reviews') }} as
select * from read_csv_auto(
    '{{ csv_path }}',
    compression='gzip',
    header=true,
    nullstr='',
    ignore_errors=true
)

{% endmacro %}
