# miscelaneas

Repositorio de proyectos varios. Cada proyecto vive en su propia carpeta en la
raíz del repositorio y es independiente de los demás: tiene su propio README,
sus dependencias y la estructura interna que mejor le convenga (paquete Python,
proyecto Julia, documento LaTeX, análisis de datos, etc.).

## Estructura

```
miscelaneas/
├── README.md            # este archivo: índice de proyectos
├── LICENSE
├── .gitignore           # reglas comunes a todos los proyectos
├── .gitattributes
└── <proyecto>/
    ├── README.md        # qué es, cómo correrlo, estado
    └── ...              # estructura propia del proyecto
```

## Proyectos

| Carpeta | Descripción | Estado |
|---|---|---|
| [`goles-esperados/`](goles-esperados/) | Modelos de goles esperados (xG) con datos abiertos de StatsBomb: revisión, seis modelos y contraste con Mundiales | v1 completa |
| [`proyecto-ejemplo/`](proyecto-ejemplo/) | Ejemplo de la convención de carpetas | plantilla |

## Convenciones

- Nombre de carpeta en minúsculas, con guiones: `mi-proyecto`.
- Cada proyecto tiene un `README.md` con descripción, requisitos y cómo ejecutarlo.
- Las dependencias se declaran dentro de la carpeta del proyecto
  (`environment.yml`, `pyproject.toml`, `Project.toml`, `renv.lock`, ...),
  nunca en la raíz.
- Si un proyecto necesita reglas de `.gitignore` propias, van en un
  `.gitignore` dentro de su carpeta.
- Datos crudos pesados no se versionan: se documenta en el README del proyecto
  de dónde se descargan.

## Agregar un proyecto

1. Crear la carpeta `<proyecto>/` en la raíz.
2. Copiar `proyecto-ejemplo/README.md` como punto de partida.
3. Agregar una fila a la tabla de proyectos de este README.
