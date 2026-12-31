# Let Germinal's config-driven afm bridge own ColabDesign patching (prevents .pth /
# ariax-accel autoloaders from double-triggering or bypassing afm_af2=false).
__ariax_formers_explicit_api_targets__ = ("colabdesign",)
