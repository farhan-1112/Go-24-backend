from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DepartmentInDB(BaseModel):
    code: str
    name: str
    categories: List[str]
    email: str
    service_area: str = "mysuru"
    active: bool = True


class ServiceAreaInDB(BaseModel):
    code: str = "mysuru"
    name: str = "Mysuru City"
    polygon: Dict[str, Any] = Field(default_factory=dict)
    # Pincodes list: strictly placeholder during initial scaffold; must be validated against official data
    pincodes: List[str] = Field(default_factory=list)
    bounds: Dict[str, float] = Field(default_factory=dict)


class ServiceAreaResponse(BaseModel):
    code: str = "mysuru"
    name: str = "Mysuru City"
    center: Dict[str, float]
    bounds: Dict[str, float]
    default_zoom: int = 12
    boundary: List[List[float]] = []  # Array of [lat, lng] coordinates for Leaflet dashed boundary
    pincodes: List[str]


class ReverseGeocodeResponse(BaseModel):
    inside_service_area: bool
    locality: str = ""
    city: str = "Mysuru"
    pincode: str = ""
    pincode_in_allow_list: bool = False
    geocode_status: str = "ok"  # "ok", "outside_bounds", "no_local_match"
    nearest_place: Optional[str] = None
    nearest_road: Optional[str] = None
    source: str = "osm_local"


class PlaceSearchItem(BaseModel):
    id: str
    name: str
    name_kn: str = ""
    type: str = "landmark"
    locality: str = ""
    pincode: str = ""
    lat: float
    lng: float
    distance_meters: float = 0.0
    source: str = "openstreetmap"


class PlaceSearchResponse(BaseModel):
    query: str
    places: List[PlaceSearchItem]
    total: int
    outside_service_area_hint: bool = False


class PublicStatsResponse(BaseModel):
    visible: bool = False
    total_complaints: Optional[int] = None
    resolved_complaints: Optional[int] = None
    avg_first_response_days: Optional[float] = None
    avg_rating: Optional[float] = None
    rating_count: Optional[int] = None
