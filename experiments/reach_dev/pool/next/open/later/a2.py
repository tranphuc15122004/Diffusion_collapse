"""the whole method on the same thirty development prompts; same file as a0"""
import runpy
def main(kit, name): runpy.run_path('jobs/a0.py')['main'](kit, name, arms=('mo',))
