# Worst test-set errors

## Model trained on every trip

| fare | predicted | miss | miles | minutes | from | to | likely reason |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| $80.00 | $2.71 | +77.29 | 0.00 | 0.1 | (blank) | (blank) | 0 miles recorded: the fare can't come from the meter |
| $66.00 | $4.45 | +61.55 | 0.81 | 0.1 | JFK Airport | JFK Airport | trip lasted 9 seconds: the trip details are broken |
| $52.00 | $2.75 | +49.25 | 0.00 | 0.2 | Midtown Center | Midtown Center | 0 miles recorded: the fare can't come from the meter |
| $52.00 | $2.77 | +49.23 | 0.00 | 0.3 | Clinton East | Clinton East | 0 miles recorded: the fare can't come from the meter |
| $52.00 | $3.05 | +48.95 | 0.11 | 0.5 | Lincoln Square West | Clinton West | trip lasted 27 seconds: the trip details are broken |
| $52.00 | $76.98 | -24.98 | 28.30 | 52.0 | World Trade Center | JFK Airport | JFK flat fare: $52 whatever the distance, so the meter formula doesn't apply |
| $2.50 | $22.59 | -20.09 | 9.40 | 0.1 | JFK Airport | JFK Airport | trip lasted 7 seconds: the trip details are broken |
| $20.00 | $2.95 | +17.05 | 0.10 | 0.1 | Long Island City/Hunters Point | Long Island City/Hunters Point | trip lasted 9 seconds: the trip details are broken |
| $35.00 | $18.57 | +16.43 | 5.94 | 11.9 | East Harlem North | LaGuardia Airport | charged more than distance and time suggest (waiting, detours, out-of-city rate?) |
| $52.00 | $63.13 | -11.13 | 21.20 | 56.1 | JFK Airport | TriBeCa/Civic Center | JFK flat fare: $52 whatever the distance, so the meter formula doesn't apply |

## Model trained without the 0-mile and under-a-minute records (evaluated on real rides)

| fare | predicted | miss | miles | minutes | from | to | likely reason |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| $52.00 | $77.44 | -25.44 | 28.30 | 52.0 | World Trade Center | JFK Airport | JFK flat fare: $52 whatever the distance, so the meter formula doesn't apply |
| $35.00 | $18.45 | +16.55 | 5.94 | 11.9 | East Harlem North | LaGuardia Airport | charged more than distance and time suggest (waiting, detours, out-of-city rate?) |
| $52.00 | $63.50 | -11.50 | 21.20 | 56.1 | JFK Airport | TriBeCa/Civic Center | JFK flat fare: $52 whatever the distance, so the meter formula doesn't apply |
| $20.92 | $30.31 | -9.39 | 6.39 | 50.3 | Schuylerville/Edgewater Park | Bedford Park | charged less than distance and time suggest (flat or negotiated fare?) |
| $52.00 | $43.03 | +8.97 | 15.14 | 29.5 | Jamaica | Upper West Side North | charged more than distance and time suggest (waiting, detours, out-of-city rate?) |
| $3.00 | $11.44 | -8.44 | 4.10 | 1.0 | Jackson Heights | Jackson Heights | charged less than distance and time suggest (flat or negotiated fare?) |
| $52.00 | $60.36 | -8.36 | 18.34 | 66.5 | JFK Airport | Clinton East | JFK flat fare: $52 whatever the distance, so the meter formula doesn't apply |
| $37.18 | $45.22 | -8.04 | 12.74 | 55.2 | Soundview/Bruckner | East Chelsea | charged less than distance and time suggest (flat or negotiated fare?) |
| $44.20 | $52.21 | -8.01 | 18.89 | 33.7 | Douglaston | Spuyten Duyvil/Kingsbridge | charged less than distance and time suggest (flat or negotiated fare?) |
| $52.00 | $59.15 | -7.15 | 20.17 | 48.5 | Lenox Hill East | JFK Airport | JFK flat fare: $52 whatever the distance, so the meter formula doesn't apply |

## Same model plus the JFK-Manhattan flat-fare rule (evaluated on real rides)

| fare | predicted | miss | miles | minutes | from | to | likely reason |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| $35.00 | $18.45 | +16.55 | 5.94 | 11.9 | East Harlem North | LaGuardia Airport | charged more than distance and time suggest (waiting, detours, out-of-city rate?) |
| $20.92 | $30.31 | -9.39 | 6.39 | 50.3 | Schuylerville/Edgewater Park | Bedford Park | charged less than distance and time suggest (flat or negotiated fare?) |
| $52.00 | $43.03 | +8.97 | 15.14 | 29.5 | Jamaica | Upper West Side North | charged more than distance and time suggest (waiting, detours, out-of-city rate?) |
| $3.00 | $11.44 | -8.44 | 4.10 | 1.0 | Jackson Heights | Jackson Heights | charged less than distance and time suggest (flat or negotiated fare?) |
| $37.18 | $45.22 | -8.04 | 12.74 | 55.2 | Soundview/Bruckner | East Chelsea | charged less than distance and time suggest (flat or negotiated fare?) |
| $44.20 | $52.21 | -8.01 | 18.89 | 33.7 | Douglaston | Spuyten Duyvil/Kingsbridge | charged less than distance and time suggest (flat or negotiated fare?) |
| $52.00 | $45.78 | +6.22 | 17.00 | 25.2 | Murray Hill | Richmond Hill | charged more than distance and time suggest (waiting, detours, out-of-city rate?) |
| $23.32 | $29.52 | -6.20 | 8.26 | 33.5 | East Flatbush/Farragut | East New York | charged less than distance and time suggest (flat or negotiated fare?) |
| $28.00 | $33.86 | -5.86 | 7.67 | 53.2 | Jackson Heights | Maspeth | charged less than distance and time suggest (flat or negotiated fare?) |
| $24.50 | $19.29 | +5.21 | 2.20 | 42.9 | West Chelsea/Hudson Yards | Midtown East | charged more than distance and time suggest (waiting, detours, out-of-city rate?) |
