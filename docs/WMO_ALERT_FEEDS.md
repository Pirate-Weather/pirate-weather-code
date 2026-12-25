# WMO Alert Feeds: Coverage and Gaps

Which agencies' alerts in the WMO Severe Weather catalog reach the API, which
don't, and what each missing one needs. The ingest is
[`ingest/WMO_Alerts_Local.py`](../ingest/WMO_Alerts_Local.py); US alerts come from
the separate NWS ingest and are not covered here.

The numbers below are a snapshot from a survey run on **2026-12-19**. Alert counts
change hour to hour; the causes change only when an agency changes its feed.

## How a catalog alert reaches the API

An alert is served only if it gets through every step below. The last column is
what loses alerts at that step.

| Step | What happens | Lost here when |
| --- | --- | --- |
| 1. Source list | `sources.json` lists each agency's `capAlertFeed` and `capAlertFeedStatus`. | The status is not `operating`, or the source is in `excluded_ids`. |
| 2. Current alerts | `v2/json/wmo_all.json` lists the catalog's current alert ids, grouped by agency. | The agency has no current alerts (normal). |
| 3. Agency feed | The agency's own RSS/Atom feed is downloaded. | The feed can't be reached or is empty. |
| 4. Matching | A feed item is kept only if its guid/id is one of that agency's current catalog ids, either exactly or as the id's last `.`/`:`/`/` segment. | The feed's ids are in a different format from the catalog's, or the feed has moved on to a newer update the catalog doesn't list yet. |
| 5. CAP checks | The CAP is fetched; its `<identifier>` must be the matched catalog id. It must be `status=Actual`, not a Cancel/Ack/Error, and have a CAP category of `Met` (or `Geo` from NVE). `urgency=Past` blocks are dropped. | The link serves a different message, or the alert is not weather. |
| 6. Area shape | Each `<area>` needs a `<polygon>`, or a geocode that's in the bundled data: [`API/data/meteoalarm_geocodes.json`](../API/data/meteoalarm_geocodes.json) (MeteoAlarm `EMMA_ID` polygons) plus [`API/data/meteoalarm_aliases.csv`](../API/data/meteoalarm_aliases.csv) (`NUTS2`, `NUTS3`, `WARNCELL`, `WARNCELLID`, `FIPS`, `CISORP` codes that map to an `EMMA_ID`). | The area has only a geocode type or value that isn't bundled, or only a `<circle>`. Nothing is logged above debug level. |

## Summary (2026-12-19)

Of the 156 catalog sources: 34 had alerts ingested, 105 had no current alerts,
4 are excluded, and 13 had current alerts but none reached the API. Among the 34,
three lose some or most areas to missing geocodes, and two lose alerts to catalog lag.
Canada loses any alert whose latest message is older than its feed's rolling window
(found on 2026-12-22; see below).

## Agencies with current alerts that ingest nothing

| Source | Country | Current alerts | Cause | What's needed |
| --- | --- | ---: | --- | --- |
| `sa-ncm-en` | Saudi Arabia | 44 | The feed guid wraps the catalog's UUID in braces: `{9eec9607-…}` vs `9eec9607-…`. | Strip `{}` from guids in `_rss_item_links_and_guids`. Small change; the CAP identifiers match the catalog. |
| `hk-hko-xx` | Hong Kong | 2 | The guid is the CAP URL, and its file name adds a `CAP-` prefix: `CAP-HK-HKO-METCTR-…` vs `HK-HKO-METCTR-…`. | Strip a leading `CAP-` after the URL guid is reduced to its file name. Updated warnings also get a new id, so catalog lag (below) applies too. |
| `es-aemet-es` | Spain | 300 | The guid is a file name (`Z_CAP_C_LEMM_…_AFAZ670901PRP22023.xml`), not the CAP identifier (`2.49.0.0.724.0.ES.…`). The CAP identifiers do match the catalog. | Match on the identifier inside each CAP instead of the guid. That means fetching every feed item (about 330 per run) and keeping those whose identifier is current. The file name only partly encodes the identifier, so deriving one from the other would be fragile. |
| `ar-smn-es` | Argentina | 60 | Same as AEMET: the guid is a file name (`2026_12_19_2103_cap_es`). The feed also keeps many old items (263 items, of which a few are current). | Same as AEMET (about 260 fetches per run). |
| `cl-meteo-es` | Chile | 10 | Same as AEMET: the guid is a page name (`evento_A684-9_2026.php`). | Same as AEMET (about 10 fetches per run). |
| `fi-fmi-xx` | Finland | 3 | The catalog lists MeteoAlarm's ids (`2.49.0.0.246.0.FI.…`). FMI's own feed uses different ids (`urn:oid:2.49.0.1.246.…`), so nothing can match. | Read `https://feeds.meteoalarm.org/feeds/meteoalarm-legacy-atom-finland` for this source instead, as the catalog already does for the other European agencies; that feed carries the catalog's ids. This needs a per-source feed override, since the URL comes from `sources.json`. |
| `id-inatews-id` | Indonesia | 9 | BMKG nowcasts are replaced every few minutes, and the catalog lags the feed, so the feed's ids are newer than the catalog's. | See catalog lag below. |
| `ru-roshydromet-en` | Russia | 166 | The feed could not be reached from the survey machine (connection failed). An earlier survey that could reach it found no items matching the catalog. | Check from the production host. If it's reachable, compare its ids with the catalog's (`2.49.0.1.643.0.20261216.022015.0281414.00.EN`). |
| `kz-kazhydromet-en` | Kazakhstan | 328 | Same host as Russia (`meteoinfo.ru`), same result. The catalog files these under `kz-kazhydromet-ru`. | Same as Russia. |
| `by-belhydromet-en` | Belarus | 18 | Same host as Russia; not reachable from the survey machine. | Same as Russia. |
| `br-inmet-pt` | Brazil | 6 | Feed not reachable from the survey machine. | Check from the production host. |
| `gn-dnm-fr` | Guinea | 1 | Feed not reachable from the survey machine. | Check from the production host. |
| `is-vedur-is` | Iceland | 1 | The feed was empty while the catalog still listed one alert. | Probably a catalog entry outliving the alert; recheck before doing anything. |

"Not reachable" may be specific to where the survey ran (some of these hosts
block foreign or datacenter traffic), so check them from the server that runs the
ingest before treating them as broken.

## Agencies that ingest, but lose areas or alerts

### Missing geocode data

| Source | Country | Areas lost | Geocode | What's needed |
| --- | --- | --- | --- | --- |
| `de-dwd-en` | Germany | 3,546 of 3,564 | `WARNCELLID` municipality cells (`8` + 8-digit municipality code, e.g. `814521610`, Gemeinde Tannenberg) | The bundled aliases have only DWD's district cells (`1…000`, `9…`, a few `5…`). Either bundle DWD's municipality warn-cell polygons (open data, the "Warngebiete Gemeinden" layer on DWD's GeoServer; about 11,000 shapes, simplified to keep the file size down), or map each municipality cell to its district (`814521610` → `114521000` → `DE343`). The district mapping needs no new data but shows a municipality's warning over the whole district. Only DWD's polygon alerts are served today. |
| `au-bom-en` | Australia | all 14 | `AMOC-AreaCode` (e.g. `NSW_PW007`, `WA_MW005`, `WA_FW081`) | A geocode file of BoM's forecast, marine and fire-weather district boundaries, which BoM publishes as spatial data. Add `AMOC-AreaCode` to `SUPPORTED_GEOCODES`, and load the file alongside the MeteoAlarm data. No Australian alerts are served today. |
| `hr-meteo-hr` | Croatia | 11 of 17 | `EMMA_ID` county codes (`HR019`, `HR023`, `HR025`, …) and `NUTS3` (`HR032`, …) | The bundled Croatian polygons are MeteoAlarm's older regions (`HR001`–`HR008`, `HR801`–`HR806`). Refresh `meteoalarm_geocodes.json` from MeteoAlarm's current geocode set, and add the current NUTS3 codes to the aliases. Other countries may have similar stale codes; a refresh would cover them too. |

### Catalog lag

The catalog updates more slowly than some agency feeds. When an agency replaces a
warning with an update under a new id, the feed carries only the new id and the
catalog only the old one, so the alert is missing until the catalog catches up.

| Source | Country | Matched | Notes |
| --- | --- | --- | --- |
| `no-met-en` | Norway | 5 of 17 | MET Norway reissues warnings every 12 hours: catalog `…261219100000.0833_7_0`, feed `…261219220000.0833_7_0`. |
| `no-nve-xx` | Norway | 14 of 35 | NVE avalanche and flood warnings are reissued daily. |
| `id-inatews-id` | Indonesia | 0 of 9 | Nowcasts are replaced every few minutes. |

A fix would relax matching for these agencies: for example, match MET Norway on
the id without its issue time, and accept the newer message when the catalog lists
an earlier version of it. This weakens the "only current catalog alerts" guarantee,
so it needs care and a per-agency rule.

### Canada: rolling feed window

`ca-msc-xx` reads the NAAD feed (`https://rss.naad-adna.pelmorex.com/`), which
lists the newest ~220 messages rather than the alerts in effect. On 2026-12-22 that
covered only 20:03–01:37 UTC, and the window is shorter when many alerts are issued.
An alert drops out of the API once its latest message scrolls out of the feed, even
if it is valid for days, and comes back when ECCC issues an update (a new message at
the top of the feed).

The WMO catalog loses these alerts too. Its oldest current Canadian alert was sent
at 19:58 UTC, minutes before the feed's oldest message, which suggests WMO builds its
Canadian list from the same rolling feed. Example: ECCC had two special weather
statements for Ottawa North – Kanata – Orléans, a freezing-rain statement sent at
22:49 UTC and a rain and wind statement sent at 18:50 UTC and valid through Thursday.
Only the first was in the feed or the catalog, so only it was served.

Because the catalog drops these alerts as well, matching against it can't recover
them. NAAD's CAP links follow a fixed pattern
(`https://capcp2.naad-adna.pelmorex.com/<date>/<sent>I<identifier>.xml`, with `-`, `:`
and the time zone written with `_`), so a catalog alert that has just left the feed
can be fetched directly. That covers only the few minutes between the two windows,
though. A real fix needs a source that lists every Canadian alert in effect, such as
ECCC's MSC Datamart (every CAP file ECCC issues) or its regional ATOM feeds. Canada
would then get its own ingest path, as the US has, with its own rule for which alerts
are still current (expiry times and which messages replace which).

## Excluded sources

`excluded_ids` in `gather_cap_polygons_async` skips these sources entirely:

| Source | Country | Notes |
| --- | --- | --- |
| `us-noaa-nws-en`, `us-noaa-nws-en-marine` | United States | Served by the NWS alert ingest. |
| `cn-cma-xx` | China | 663 current alerts. The feed is hosted by WMO. The reason for excluding it is not recorded. |
| `mo-smg-xx` | Macao | 1 current alert. The reason is not recorded. |
| `co-ungrd-es` | Colombia | Not in `sources.json` at survey time. |
| `mv-ndmc-en` | Maldives | Not in `sources.json` at survey time. |

## Other known issues

- DWD names its polygon areas "polygonal event area", and that name is what the
  API shows as the region.
