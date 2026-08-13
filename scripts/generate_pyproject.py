import importlib.metadata
import ast
import sys
from pathlib import Path

# Common Python standard library modules to ignore
STD_LIB = {
    "sys", "os", "time", "zlib", "math", "re", "json", "typing",
    "collections", "pathlib", "functools", "itertools", "dataclasses"
}

def get_imports_from_file(file_path: Path):
    """Extract top-level imports from a Python source file using AST."""
    tree = ast.parse(file_path.read_text())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module.split('.')[0])
    return imports

def main():
    project_root = Path.cwd()
    pyproject_file = project_root / "pyproject.toml"

    if pyproject_file.exists():
        print("⚠️  pyproject.toml already exists! Overwriting...")

    # 1. Collect imports across all local .py files
    detected_imports = set()
    for py_file in project_root.glob("*.py"):
        if py_file.name == Path(__file__).name:
            continue
        detected_imports.update(get_imports_from_file(py_file))

    # 2. Filter out standard library modules
    third_party_imports = detected_imports - STD_LIB

    # 3. Match top-level imports to installed packages
    installed_packages = importlib.metadata.packages_distributions()
    dependencies = []

    for imp in sorted(third_party_imports):
        if imp in installed_packages:
            dist_names = installed_packages[imp]
            for dist_name in dist_names:
                try:
                    version = importlib.metadata.version(dist_name)
                    dependencies.append(f'"{dist_name}>={version}"')
                except importlib.metadata.PackageNotFoundError:
                    continue

    # Format Python version (e.g. >=3.10)
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}"

    # 4. Construct pyproject.toml string
    deps_formatted = ",\n".join(f"    {dep}" for dep in dependencies)

    toml_content = f"""[project]
name = "{project_root.name.lower().replace(' ', '-')}"
version = "0.1.0"
description = "GPU Visual Quine Search"
readme = "README.md"
requires-python = ">={py_version}"
dependencies = [
{deps_formatted}
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
"""

    # 5. Write to pyproject.toml
    pyproject_file.write_text(toml_content)
    print("✅ Created pyproject.toml successfully!\n")
    print("Generated contents:")
    print("-------------------")
    print(toml_content)

if __name__ == "__main__":
    main()