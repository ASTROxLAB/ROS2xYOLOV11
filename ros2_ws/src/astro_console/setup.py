import os
from glob import glob

from setuptools import setup

package_name = "astro_console"

setup(
    name=package_name,
    version="0.2.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/web", [f for f in glob("web/*") if os.path.isfile(f)]),
        ("share/" + package_name + "/web/css", glob("web/css/*.css")),
        ("share/" + package_name + "/web/js", glob("web/js/*.js")),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="ASTROx Team",
    maintainer_email="astrox@lab.local",
    description="Web operator console for the tractor sprayer.",
    license="Proprietary",
    entry_points={"console_scripts": ["web_console = astro_console.web_gateway:main",
                                      "hw_benchmark = astro_console.hw_benchmark:main"]},
)
