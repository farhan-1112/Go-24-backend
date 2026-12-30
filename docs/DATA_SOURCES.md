# Data Sources & Geographic Attribution — Go-24

## 1. OpenStreetMap Map Tiles & Place Gazetteer

- **Data Source**: [OpenStreetMap](https://www.openstreetmap.org/) contributors
- **License**: Open Database License ([ODbL 1.0](https://www.openstreetmap.org/copyright))
- **Required UI Attribution**: `© OpenStreetMap contributors` with link to `https://www.openstreetmap.org/copyright`, rendered on all interactive `MapView` and `LocationPicker` components.
- **Collection**: `go24_complaints.places` (plus provenance document in `go24_complaints.dataset_metadata`, `code: "osm_mysuru_places"`).
- **Extraction Method**: One-off bounded query via the public Overpass API (`https://overpass-api.de/api/interpreter`), filtered strictly to the Mysuru service polygon via Shapely, normalized locally, and stored with `osm_id`, `osm_type`, `name`, `name:kn`, centroid coordinates, and optional `addr:postcode`.

### Overpass Query Used
```overpassql
[out:json][timeout:90][bbox:12.23,76.57,12.385,76.745];
(
  nwr["place"]["name"];
  nwr["highway"]["name"];
  nwr["amenity"~"hospital|clinic|school|college|university|bus_station|marketplace|place_of_worship|police|townhall|library|post_office"]["name"];
  nwr["highway"="bus_stop"]["name"];
  nwr["railway"~"station|halt"]["name"];
  nwr["tourism"~"attraction|museum|zoo|viewpoint"]["name"];
  nwr["historic"]["name"];
  nwr["leisure"~"park|garden"]["name"];
  nwr["shop"="mall"]["name"];
  nwr["office"="government"]["name"];
  nwr["landuse"~"residential|commercial|retail"]["name"];
);
out center tags;
```

## 2. Service Area Boundary & Pincodes

- **Authoritative Geofence (`service_areas.code = "mysuru"`)**: Currently uses the project's configured Mysuru boundary polygon (`DEFAULT_MYSURU_POLYGON`, `262.28 km²`) and postal pincode allow-list (`570001`–`570030`) seeded by `backend/app/db/seed.py`.
- **Reference Comparison**: Compared during migration against OSM administrative boundary relation **`19125269`** (*Mysuru local_authority*, `86.30 km²`). The existing service polygon encloses `100%` of relation `19125269` plus the surrounding peri-urban Ring Road collar (`175.98 km²`). Replacing this placeholder polygon with official Mysuru City Corporation (MCC) ward GIS boundaries before municipal launch remains tracked as an open milestone item.

## 3. Legal & Compliance Notes *(Needs Legal Review)*

1. **ODbL Derived Database Review (`Needs Legal Review`)**: While displaying OSM tiles and place markers in the Go-24 UI is a Produced Work covered by standard OSM attribution, any future public API bulk export or distribution of merged `go24_complaints.places` datasets alongside proprietary municipal GIS layers should undergo formal ODbL Share-Alike / Collective Database review.
2. **Tile Provider Privacy Notice (`Needs Legal Review`)**: Loading map tiles in citizens' and officers' browsers connects directly to the configured tile provider (`tile.openstreetmap.org` by default), transmitting the viewer's IP address, browser User-Agent, and requested tile coordinates. `Referrer-Policy: strict-origin-when-cross-origin` prevents URL paths and complaint tracking IDs from being leaked in `Referer` headers.
