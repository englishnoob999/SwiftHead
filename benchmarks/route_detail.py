"""Optional route diagnostics. No data-dependent selection or host reads on GPU."""
import os

def detail_enabled():
    return os.getenv('SWIFTHEAD_DETAIL_ROUTES','0')=='1'

def route_detail(config):
    backend=config.get('backend','packed')
    if backend=='compact':
        backend+=f"-w{config['width']}-l{config['local']}"
    return f"{backend}__{config.get('refiner','native')}"

def route_key(role,config):
    return f'{role}_detail_{route_detail(config)}_rows'
