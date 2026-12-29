// Written by `WRITE_EXAMPLES=1 cargo test -p lens-web-render --test protocol` in `engine/`.
// If something here does not compile, `protocol.ts` and the types of the engine differ.
import type * as P from "./protocol";

/** Nothing is optional. */
type Whole<T> = T extends object ? { [K in keyof T]-?: Whole<T[K]> } : T;
/** One member for every name. */
type Names<T extends string> = { [K in T]: K };
/** One member for every kind. */
type Kinds<T extends { kind: string }> = { [K in T["kind"]]: Whole<Extract<T, { kind: K }>> };

export const opened: Whole<P.Opened> = {
  "anatomy": [
    "sagittal",
    "coronal",
    "axial"
  ],
  "channels": [
    {
      "channel": 0,
      "color": {
        "map": "gray"
      },
      "gamma": 1.0,
      "invert": false,
      "marks": false,
      "window": {
        "high": 240.0,
        "low": -160.0
      }
    }
  ],
  "dataType": "int16",
  "images": [
    {
      "name": "first",
      "path": "0"
    }
  ],
  "info": {
    "channels": [
      {
        "active": true,
        "color": "#ffffff",
        "invert": false,
        "name": "CT",
        "scale": {
          "intercept": -1024.0,
          "slope": 1.0
        },
        "unit": "HU",
        "window": {
          "high": 240.0,
          "low": -160.0
        }
      }
    ],
    "exact": true,
    "initialIndex": [
      256,
      192,
      20
    ],
    "initialTime": 0,
    "isFilm": false,
    "levels": [
      {
        "across": [
          {
            "c": 1,
            "t": 1,
            "x": 64,
            "y": 64,
            "z": 16
          },
          null,
          null
        ],
        "chunk": {
          "c": 1,
          "t": 1,
          "x": 64,
          "y": 64,
          "z": 1
        },
        "computed": false,
        "container": {
          "c": 1,
          "t": 1,
          "x": 64,
          "y": 64,
          "z": 16
        },
        "geometry": {
          "offset": [
            0.0,
            0.0,
            0.0
          ],
          "scale": [
            1.0,
            1.0,
            1.0
          ],
          "size": [
            512,
            384,
            40
          ]
        },
        "reduction": "none"
      },
      {
        "across": [
          null,
          null,
          null
        ],
        "chunk": {
          "c": 1,
          "t": 1,
          "x": 64,
          "y": 64,
          "z": 1
        },
        "computed": true,
        "container": null,
        "geometry": {
          "offset": [
            0.5,
            0.5,
            0.0
          ],
          "scale": [
            2.0,
            2.0,
            1.0
          ],
          "size": [
            256,
            192,
            40
          ]
        },
        "reduction": "mean"
      }
    ],
    "noData": -1024.0,
    "registration": "declared",
    "semantics": "intensity",
    "space": {
      "frame": "patient",
      "indexToWorld": [
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0
      ],
      "unit": "millimeter"
    },
    "timeAxis": {
      "step": 0.5,
      "unit": "second"
    },
    "times": 3,
    "voxel": "i16"
  },
  "moments": [
    0.0,
    0.5
  ],
  "name": "scan",
  "notes": [
    "store:unpacked"
  ],
  "units": {
    "length": "mm",
    "time": "s"
  },
  "view": {
    "channels": [
      {
        "channel": 0,
        "color": {
          "map": "gray"
        },
        "gamma": 1.0,
        "invert": false,
        "marks": false,
        "window": {
          "high": 240.0,
          "low": -160.0
        }
      }
    ],
    "convention": "neurological",
    "crosshair": true,
    "focus": [
      20.0,
      20.0,
      20.0
    ],
    "interpolation": "linear",
    "mixing": "add",
    "playing": "time",
    "slab": {
      "projection": "maximum",
      "slices": [
        1,
        1,
        1
      ]
    },
    "sliceDetail": "full",
    "stepMs": 100.0,
    "time": 1,
    "volume": {
      "clip": [
        [
          0.0,
          1.0
        ],
        [
          0.0,
          1.0
        ],
        [
          0.0,
          1.0
        ]
      ],
      "cutFaces": true,
      "density": 0.1,
      "detail": "screen",
      "floor": 0.08,
      "interpolation": "linear",
      "lighting": 0.6,
      "mode": "maximum",
      "surface": 0.5
    }
  }
};

export const gpu: Whole<P.GpuDescription> = {
  "interface": "webgpu",
  "name": "a GPU",
  "software": false,
  "textureEdge": 8192
};

export const tick: Whole<P.TickMessage> = {
  "cancel": [
    2
  ],
  "report": {
    "channels": [
      0
    ],
    "ignored": [
      {
        "kind": "time"
      }
    ],
    "keepsPicture": false,
    "loading": 1,
    "problem": "server",
    "shown": {
      "slices": [
        20,
        20,
        20
      ],
      "time": 1
    },
    "viewports": [
      {
        "camera": {
          "center": [
            20.0,
            20.0,
            20.0
          ],
          "kind": "plane",
          "normal": "z",
          "scale": 0.5
        },
        "channels": [
          {
            "absent": 2,
            "channel": 0,
            "covered": true,
            "failed": 1,
            "gaps": false,
            "leftOut": 0,
            "pending": 1,
            "range": [
              -1024.0,
              3071.0
            ],
            "wanted": 6
          }
        ],
        "detail": {
          "factor": [
            1.0,
            1.0,
            1.0
          ],
          "keepsPace": true,
          "level": 0,
          "limited": false,
          "reduction": "none",
          "saving": "on"
        },
        "exact": true,
        "fitted": false,
        "from": "front",
        "id": 1,
        "plane": {
          "edges": [
            "R",
            "L",
            "A",
            "P"
          ],
          "frame": {
            "du": [
              1.0,
              0.0,
              0.0
            ],
            "dv": [
              0.0,
              1.0,
              0.0
            ],
            "origin": [
              0.0,
              0.0,
              0.0
            ]
          },
          "fromVolume": true,
          "slices": [
            20,
            1
          ]
        },
        "scaleBar": {
          "label": "50 mm",
          "pixels": 100.0
        },
        "state": "complete",
        "zoom": 2.0
      }
    ]
  },
  "start": [
    {
      "affinity": 7,
      "id": 1,
      "rank": 0,
      "request": "{}"
    }
  ],
  "trouble": {
    "kind": "lost",
    "message": "gone"
  },
  "wake": 1000.5
};

export const troubles: Kinds<P.Trouble> = {
  "fault": {
    "kind": "fault",
    "message": "0/c/0"
  },
  "lost": {
    "kind": "lost",
    "message": "0/c/0"
  },
  "memory": {
    "kind": "memory",
    "message": "0/c/0"
  }
};

export const readerEvents: Kinds<P.ReaderEvent> = {
  "abort": {
    "id": 1,
    "kind": "abort"
  },
  "block": {
    "job": 1,
    "kind": "block"
  },
  "contrast": {
    "contrast": {
      "isFinal": true,
      "looksLikeLabels": true,
      "middle": [
        12,
        30,
        4
      ],
      "outside": 0.0,
      "range": {
        "high": 4095.0,
        "low": 0.0
      },
      "window": {
        "high": 900.0,
        "low": 20.0
      }
    },
    "job": 1,
    "kind": "contrast"
  },
  "failed": {
    "failure": "damaged",
    "job": 1,
    "kind": "failed",
    "message": "0/c/0"
  },
  "fetch": {
    "id": 1,
    "isFresh": true,
    "kind": "fetch",
    "limit": 20,
    "path": "0/c/0",
    "range": "bytes=-20",
    "samples": 4096
  },
  "histogram": {
    "histogram": {
      "counts": [
        1,
        1
      ],
      "high": 2.0,
      "low": 1.0
    },
    "job": 1,
    "kind": "histogram"
  },
  "idle": {
    "kind": "idle"
  },
  "otsu": {
    "job": 1,
    "kind": "otsu",
    "otsu": {
      "code": 1310.0,
      "isExact": false,
      "isUsual": true,
      "planes": [
        0,
        2,
        4
      ],
      "samples": 1048576
    }
  },
  "values": {
    "job": 1,
    "kind": "values",
    "values": [
      {
        "code": "0/c/0",
        "physical": 1.5
      }
    ]
  },
  "working": {
    "kind": "working"
  }
};

export const videoSteps: Kinds<P.VideoStep> = {
  "abort": {
    "kind": "abort",
    "part": 1
  },
  "chunk": {
    "id": 1,
    "kind": "chunk"
  },
  "decode": {
    "isKey": true,
    "kind": "decode",
    "stamp": 1
  },
  "failed": {
    "failure": "damaged",
    "id": 1,
    "kind": "failed"
  },
  "fetch": {
    "isFresh": true,
    "kind": "fetch",
    "limit": 20,
    "part": 1
  },
  "finish": {
    "kind": "finish"
  },
  "idle": {
    "kind": "idle"
  },
  "start": {
    "isInSoftware": true,
    "kind": "start"
  }
};

export const states: Names<P.ViewportState> = {
  "complete": "complete",
  "incomplete": "incomplete",
  "loading": "loading",
  "preview": "preview"
};

export const savings: Names<NonNullable<P.ViewportReport["detail"]["saving"]>> = {
  "off": "off",
  "on": "on"
};

export const ignored: Kinds<P.Ignored> = {
  "focus": {
    "kind": "focus"
  },
  "repeated-channel": {
    "channel": 1,
    "kind": "repeated-channel"
  },
  "surplus-channel": {
    "channel": 2,
    "kind": "surplus-channel"
  },
  "time": {
    "kind": "time"
  },
  "unknown-channel": {
    "channel": 9,
    "kind": "unknown-channel"
  }
};

export const directions: Names<P.Direction> = {
  "A": "A",
  "I": "I",
  "L": "L",
  "P": "P",
  "R": "R",
  "S": "S"
};

export const anatomies: Names<NonNullable<P.Opened["anatomy"][0]>> = {
  "axial": "axial",
  "coronal": "coronal",
  "sagittal": "sagittal"
};

export const voxels: Names<P.VoxelType> = {
  "f32": "f32",
  "i16": "i16",
  "u16": "u16",
  "u32": "u32",
  "u8": "u8"
};

export const semantics: Names<P.Semantics> = {
  "intensity": "intensity",
  "labels": "labels",
  "rgb": "rgb"
};

export const reductions: Names<P.Reduction> = {
  "maximum": "maximum",
  "mean": "mean",
  "mode": "mode",
  "none": "none",
  "sample": "sample",
  "unknown": "unknown"
};

export const registrations: Names<P.SourceInfo["registration"]> = {
  "assumed": "assumed",
  "declared": "declared"
};

export const frames: Names<P.SourceInfo["space"]["frame"]> = {
  "image": "image",
  "patient": "patient"
};

export const failures: Names<P.Failure> = {
  "changed": "changed",
  "damaged": "damaged",
  "not-allowed": "not-allowed",
  "offline": "offline",
  "server": "server",
  "signed-out": "signed-out"
};

export const machine: Whole<P.Machine> = {
  "handheld": false,
  "memoryGb": 8.0,
  "workers": 4
};

export const stage: Whole<P.Stage> = {
  "background": "#000000",
  "lines": "#ffffff",
  "pending": "#000000",
  "pixelRatio": 2.0,
  "size": [
    800,
    600
  ],
  "viewports": [
    {
      "background": "#000000",
      "height": 300.0,
      "id": 1,
      "look": "z",
      "width": 400.0,
      "x": 0.0,
      "y": 0.0
    }
  ]
};

export const view: Whole<P.View> = {
  "channels": [
    {
      "channel": 0,
      "color": {
        "map": "gray"
      },
      "gamma": 1.0,
      "invert": false,
      "marks": false,
      "window": {
        "high": 240.0,
        "low": -160.0
      }
    }
  ],
  "convention": "neurological",
  "crosshair": true,
  "focus": [
    20.0,
    20.0,
    20.0
  ],
  "interpolation": "linear",
  "mixing": "add",
  "playing": "time",
  "slab": {
    "projection": "maximum",
    "slices": [
      1,
      1,
      1
    ]
  },
  "sliceDetail": "full",
  "stepMs": 100.0,
  "time": 1,
  "volume": {
    "clip": [
      [
        0.0,
        1.0
      ],
      [
        0.0,
        1.0
      ],
      [
        0.0,
        1.0
      ]
    ],
    "cutFaces": true,
    "density": 0.1,
    "detail": "screen",
    "floor": 0.08,
    "interpolation": "linear",
    "lighting": 0.6,
    "mode": "maximum",
    "surface": 0.5
  }
};

export const colors: P.ChannelView["color"][] = [
  {
    "solid": "#ffffff"
  },
  {
    "map": "viridis"
  }
];

export const gestures: Kinds<P.Gesture> = {
  "fit": {
    "kind": "fit"
  },
  "look": {
    "from": "front",
    "kind": "look"
  },
  "orbit": {
    "dx": 1.0,
    "dy": 2.0,
    "kind": "orbit"
  },
  "pan": {
    "dx": 1.0,
    "dy": 2.0,
    "kind": "pan"
  },
  "perspective": {
    "fieldOfView": 30.0,
    "kind": "perspective"
  },
  "place": {
    "camera": {
      "center": [
        20.0,
        20.0,
        20.0
      ],
      "kind": "plane",
      "normal": "z",
      "scale": 0.5
    },
    "fitted": true,
    "kind": "place"
  },
  "zoom": {
    "factor": 2.0,
    "kind": "zoom",
    "x": 1.0,
    "y": 2.0
  }
};

export const cameras: Kinds<P.Camera> = {
  "plane": {
    "center": [
      20.0,
      20.0,
      20.0
    ],
    "kind": "plane",
    "normal": "z",
    "scale": 0.5
  },
  "volume": {
    "center": [
      20.0,
      20.0,
      20.0
    ],
    "fieldOfView": 30.0,
    "kind": "volume",
    "orientation": [
      0.0,
      0.0,
      0.0,
      1.0
    ],
    "scale": 0.5
  }
};

export const viewpoints: Names<Extract<P.Gesture, { kind: "look" }>["from"]> = {
  "front": "front",
  "side": "side",
  "tilted": "tilted",
  "top": "top"
};

export const looks: Names<P.Look> = {
  "volume": "volume",
  "x": "x",
  "y": "y",
  "z": "z"
};

export const modes: Names<P.VolumeMode> = {
  "composite": "composite",
  "maximum": "maximum",
  "mean": "mean",
  "surface": "surface"
};

export const details: Names<P.VolumeStyle["detail"]> = {
  "full": "full",
  "screen": "screen"
};

export const projections: Names<P.Projection> = {
  "maximum": "maximum",
  "mean": "mean",
  "minimum": "minimum"
};

export const mixings: Names<NonNullable<P.View["mixing"]>> = {
  "add": "add",
  "maximum": "maximum"
};

export const interpolations: Names<NonNullable<P.View["interpolation"]>> = {
  "linear": "linear",
  "nearest": "nearest"
};

export const conventions: Names<NonNullable<P.View["convention"]>> = {
  "as-stored": "as-stored",
  "neurological": "neurological",
  "radiological": "radiological"
};

export const playings: Names<NonNullable<P.View["playing"]>> = {
  "time": "time",
  "x": "x",
  "y": "y",
  "z": "z"
};

export const colorMaps: Names<P.ColorMapName> = {
  "cividis": "cividis",
  "coolwarm": "coolwarm",
  "gray": "gray",
  "inferno": "inferno",
  "magma": "magma",
  "plasma": "plasma",
  "viridis": "viridis"
};
