"""Vues modulaires de l'interface Streamlit CyberGuard."""

from .alerts_view import render_alerts_view
from .evaluation_view import render_evaluation_view
from .mitre_view import render_mitre_view
from .network_view import render_network_view
from .overview import render_overview
from .settings_view import render_settings_view
from .web_view import render_web_view

__all__ = [
    "render_overview",
    "render_network_view",
    "render_web_view",
    "render_alerts_view",
    "render_mitre_view",
    "render_evaluation_view",
    "render_settings_view",
]
