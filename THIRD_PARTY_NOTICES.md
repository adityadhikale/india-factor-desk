# Third-party notices

factordesk's own code is under the [factordesk Noncommercial License 1.0](LICENSE). The built package (the wheel) also ships
a compiled dashboard page and font files made by others. Their licences and notices are below.
Libraries that are only installed as dependencies (pandas, FastAPI and the rest) keep their own
licence files in their own packages; the full list with versions is in `uv.lock` and
`frontend/package-lock.json`.

## Code bundled into the dashboard page

| Package | Version | Licence | Copyright |
| --- | --- | --- | --- |
| [Apache ECharts](https://echarts.apache.org/) | 6.1.0 | Apache-2.0 | The Apache Software Foundation |
| [ZRender](https://github.com/ecomfe/zrender) | 6.1.0 | BSD-3-Clause | Baidu Inc. |
| [React and React DOM](https://react.dev/) | 19.3.1 | MIT | Meta Platforms, Inc. and affiliates |
| [scheduler](https://github.com/facebook/react) | 0.28.0 | MIT | Meta Platforms, Inc. and affiliates |
| [TanStack Query](https://tanstack.com/query) | 5.108.4 | MIT | Tanner Linsley |
| [Downshift](https://github.com/downshift-js/downshift) | 9.5.0 | MIT | PayPal |
| [compute-scroll-into-view](https://github.com/scroll-into-view/compute-scroll-into-view) | 3.2.2 | MIT | Cody Olsen |
| [prop-types](https://github.com/facebook/prop-types), react-is | 15.8.1, 18.3.1 | MIT | Meta Platforms, Inc. and affiliates |
| [@babel/runtime](https://babel.dev/) | 7.29.14 | MIT | Sebastian McKenzie and other contributors |
| [tslib](https://github.com/microsoft/tslib) | 2.9.1 | 0BSD | Microsoft Corporation |
| [Lucide](https://lucide.dev/) (lucide-react) | 1.86.0 | ISC | Lucide Icons and Contributors |
| [clsx](https://github.com/lukeed/clsx) | 2.1.1 | MIT | Luke Edwards |
| [tailwind-merge](https://github.com/dcastil/tailwind-merge) | 3.7.3 | MIT | Dany Castillo |

The full licence texts are in each package's folder under `frontend/node_modules/` after
`npm --prefix frontend ci`, and at the links above.

The NOTICE file of Apache ECharts reads:

```text
Apache ECharts
Copyright 2017-2026 The Apache Software Foundation

This product includes software developed at
The Apache Software Foundation (https://www.apache.org/).
```

## Fonts

These fonts are under the [SIL Open Font License 1.1](https://openfontlicense.org/). The licence text
sits next to each font file.

| Font | Where | Copyright |
| --- | --- | --- |
| IBM Plex Sans | `frontend/src/assets/fonts/` | IBM Corp., Reserved Font Name "Plex" |
| Instrument Sans | `backend/factordesk/report/fonts/` | The Instrument Sans Project Authors |
| STIX Two | `backend/factordesk/report/fonts/` | The STIX Fonts Project Authors |

## Data

No market or factor data is stored in this repository or in the package. factordesk downloads data
on your machine at run time, and that data stays under each provider's terms.
