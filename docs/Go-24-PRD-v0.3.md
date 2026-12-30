# Go-24 Civic Complaints Platform — PRD v0.3 Map & Geocoding Delta

This amendment supersedes all Google Maps Platform requirements in [Go-24-PRD-v0.2.md](Go-24-PRD-v0.2.md) (§§6.1.5, 6.6, 11.3, 11.5, 11.8, 11.13, and 11.14).

## Summary of Architectural Changes (v0.3)

| Section | v0.2 Specification | v0.3 OpenStreetMap & Leaflet Specification |
|---|---|---|
| **§6.1.5 New Complaint Location Step** | Google Maps pin + Google Places Autocomplete | Lazy-loaded **Leaflet 1.9.4** + `react-leaflet` 4.2.1 map with **OpenStreetMap** raster tiles (`© OpenStreetMap contributors`), dashed Mysuru boundary polygon, `maxBounds` panning constraint, accessible combobox querying local MongoDB Mysuru `places` gazetteer (`GET /api/v1/meta/places/search`), "Use My Current Location" single GPS read with accuracy circle and outside-Mysuru protection, and keyboard pin nudge controls. |
| **§6.6 Service Area & Place DB** | Dynamic Google Geocoding lookup + static pincodes | `go24_complaints.places` (~2,504 Mysuru OSM nodes/ways inside `DEFAULT_MYSURU_POLYGON`, ODbL-1.0) built offline via `backend/scripts/build_gazetteer.py`; authoritative `service_areas.polygon` unchanged (`262.28 km²`); allow-listed pincodes strictly validated against `service_areas.pincodes`. |
| **§11.3 Frontend Stack** | `@vis.gl/react-google-maps` | `leaflet@1.9.4` + `react-leaflet@4.2.1` code-split via `React.lazy(() => import("./LeafletMapCore"))`. |
| **§11.5 Backend Services** | `GeocodeService` calling Google Geocoding API | `PlaceService` serving normalized/variant/typo-tolerant prefix search & local nearest road/locality reverse lookup with zero runtime external API calls by default. Optional flagged-OFF Photon search & Nominatim reverse (`<= 1 req/s` global lock). |
| **§11.8 API Endpoints** | `/meta/service-area`, `/meta/reverse-geocode` | Added `GET /api/v1/meta/places/search` (max 8 suggestions, IP rate-limited); extended `/meta/service-area` with `default_zoom` and simplified Leaflet `boundary`; `/meta/reverse-geocode` powered by `PlaceService`. |
| **§11.13 Security Headers & Privacy** | CSP allowing `maps.googleapis.com` / `maps.gstatic.com` | CSP permits only configured tile origin (`tile.openstreetmap.org` default) + fonts; `Referrer-Policy: strict-origin-when-cross-origin` enforced via FastAPI header, `<meta name="referrer">`, and Leaflet `referrerPolicy` so tile requests never leak tracking IDs. Privacy page discloses tile provider IP/viewport visibility. |
| **§11.14 Environment Configuration** | `VITE_GOOGLE_MAPS_BROWSER_KEY`, `GOOGLE_GEOCODING_SERVER_KEY` | Removed all Google Maps keys; added `VITE_MAP_TILE_URL`, `VITE_MAP_ATTRIBUTION`, `VITE_MAP_MAX_ZOOM`, `VITE_MAP_SUBDOMAINS`, `PLACE_SEARCH_RATE_LIMIT_PER_MIN`, `REVERSE_GEOCODE_RATE_LIMIT_PER_MIN`, `PHOTON_ENABLED`, `NOMINATIM_REVERSE_ENABLED`, `GEOCODER_CONTACT_EMAIL`. |
