import reflex as rx
from reflex.plugins.sitemap import SitemapPlugin

config = rx.Config(
    app_name="vocal_id_gatekeeper",
    plugins=[SitemapPlugin()],
)
