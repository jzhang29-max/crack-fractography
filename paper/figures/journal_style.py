"""House style for the paper's figures, from the target journals' own rules.

Every constant here traces to a published instruction from Elsevier (Materials
Characterization, Engineering Failure Analysis) or IOP (Measurement Science and
Technology), not to taste. The rules that changed these figures most:

  NO TITLE INSIDE THE ARTWORK.  IOP: "Do not title a figure, the description of it goes
  in the figure caption." Elsevier: a caption is a brief title "(not displayed on the
  figure itself)" plus a description. Our plates each carried a declarative sentence as an
  in-figure title, which is a slide convention and the clearest single tell that a figure
  did not come from a journal. It travels with a family -- chatty annotations inside the
  axes -- and those go too.

  NO NUMERIC LABELS ON BARS.  The figure shows the shape of a comparison; the numbers,
  with their precision, belong in a table.

  BARS START AT ZERO.  A truncated value axis under bars is the one thing in this set a
  reviewer will call a misrepresentation. Where a difference is too small to see from
  zero, the answer is a different chart, not a cropped axis.

  FULL BOX, NO GRID.  All four spines, ticks on the left and bottom, no gridlines.

  COLOUR ENCODES IDENTITY, NOT VERDICT.  Which specimen, which method -- never
  pass/fail. A reader in greyscale must lose nothing, so both publishers' colour policies
  are satisfied by designing greyscale-first and letting colour be optional.

  (a), (b), (c).  Lower case, in parentheses, at the panel corner; the caption addresses
  panels by letter.

  ARIAL, EMBEDDED.  Elsevier names Arial/Helvetica. matplotlib's PDF default is Type 3,
  which Elsevier rejects; fonttype 42 embeds TrueType instead.

  COLUMN WIDTHS.  Elsevier: 90 mm single, 140 mm 1.5-column, 190 mm double. Design at one
  of them so no rescaling happens and the type size specified is the type size printed.
"""
import os

import matplotlib
import matplotlib.pyplot as plt

MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM      # Elsevier column widths, inches
PAGEW = 6.37                                    # our own page text block, inches

#: Lettering must finish at >= 7 pt printed; both publishers ask for 8-12 pt at final
#: size. These are the sizes AT PRINT SIZE, so a plate must be drawn at its printed width.
BODY, LABEL, TICK, PANEL = 8.5, 8.5, 8.0, 9.0
#: Lettering must FINISH at 8 pt or larger at the width the journal prints the figure.
#: 6 pt is the separate, lower floor for sub- and superscripts only. The floor was 7 pt
#: until the convention audit; both publishers ask for 8-12 pt at final size.
FLOOR = 8.0
SCRIPT_FLOOR = 6.0

#: Elsevier's Guide for Authors asks the author to state each figure's column class, so
#: it is recorded per figure rather than left for a production editor to guess.
COLUMN_CLASS = {
    # the revised manuscript's narrative figures. F3 replaces both P6 and T6, which are
    # kept below because the longer draft (paper/draft.pdf) still places P6.
    "F1 - workflow": ("double", W2),
    "F2 - how each modality sees a crack": ("double", W2),
    "F3 - detection stages, both modalities": ("double", W2),
    "F4 - what is measured": ("double", W2),
    "F5 - over- and under-counting": ("double", W2),
    "P1 - public scores": ("1.5-column", W15),
    "P2 - the two sensitivities": ("double", W2),
    "P5 - the pixel budget in both arms": ("double", W2),
    "P2 - operating curve": ("1.5-column", W15),
    "P3 - width sensitivity": ("1.5-column", W15),
    "P4 - baselines": ("1.5-column", W15),
    "P5 - pixel budget": ("1.5-column", W15),
    "P6 - pipeline in pictures": ("double", W2),
    "P7 - workflow": ("double", W2),
    "P8 - crack overlap": ("double", W2),
    "txm_transfer": ("double", W2),
    "T1 - TXM stages": ("double", W2),
    "T2 - TXM ceiling": ("double", W2),
    "T3 - TXM operating curve": ("double", W2),
    "T4 - TXM pixel budget": ("double", W2),
    "T5 - overlap with its ceiling": ("double", W2),
    "T6 - the SEM detector's stages on TXM": ("double", W2),
}

#: COLOUR, AND WHAT IT IS FOR. This figure set was greyscale-first. That was defensible
#: and it was not what these journals print: across 129 published figure files opened
#: from Elsevier's and IOP's own CDNs (13 papers, 2025-2026, Materials Characterization,
#: Engineering Failure Analysis, Measurement Science and Technology) the median figure
#: uses 2 hue families and 76% use three or fewer, at a median saturation of 0.54.
#: Online colour is free and automatic at all three -- Elsevier: "In the online version,
#: the figures will appear in color regardless of whether the author pays for printed
#: color."
#:
#: So: colour, but a journal's amount of it. Two hues carry everything quantitative and
#: one neutral ramp carries the rest. The rules that were never about colour -- identity
#: not verdict, and greyscale must survive -- are unchanged.
INK = "#000000"
G_DARK, G_MID, G_LIGHT = "#333333", "#808080", "#c8c8c8"

#: THE TWO HUES, measured rather than chosen. OKLab dE x100 between them after
#: simulating deuteranopia, protanopia and tritanopia (Machado 2009 matrices, severity
#: 1.0), and the luminance gap that decides whether they survive a greyscale print:
#:   #1F4E9C vs #D95F02   worst-CVD 25.7   luminance gap 0.148   -- both bars cleared
#: The obvious alternative, ColorBrewer Dark2 teal + orange, which is close to what
#: Materials Characterization actually printed in 2025, scores worst-CVD 11.6 with a
#: luminance gap of 0.031: it would survive colour and COLLAPSE in greyscale. Neither
#: Set2 nor Dark2 survives past two hues at all -- Set2 blue vs pink is dE 1.5 under
#: protanopia, Dark2 teal vs pink is 1.7 -- and nothing in this paper needs more than
#: two, which is also what the published figures do.
ACCENT = "#1F4E9C"          # the series under discussion, and the detector's own output
ACCENT2 = "#D95F02"         # the one other series, where there is one
SERIES = [ACCENT, ACCENT2, G_DARK, G_MID, G_LIGHT]

#: OVERLAY COLOURS, measured against THIS corpus rather than against white. The field
#: Figures 1 and 2 are drawn from has grey percentiles 1/5/25/50/75/95/99 =
#: 85/144/154/159/164/177/247, and worst-case CVD separation from those greys is what
#: decides whether a mask can be seen on it. `cvd_separation` below is that
#: measurement, restored: it was run once, its results were written into this comment
#: and the code was not kept, so for a year nothing could check them or measure a new
#: colour.
#:
#: AND THE RESTORED MEASUREMENT CORRECTS THE TABLE IT REPRODUCES. The recorded numbers
#: come back exactly -- but only when the 1st-percentile grey, 85, is left out of the
#: set, which the comment quoting "1/5/25/..." did not say. Against the whole
#: distribution the dark colours lose most of their margin, because a dark overlay on
#: a dark grey is the case that was skipped, and dark greys are where cracks are:
#:        colour            on 144-247 (as recorded)     on 85-247 (the real field)
#:   #1F4E9C blue                 21.7  <- "best"               7.8  <- worst
#:   #D95F02 orange               13.4                         13.4
#:   #D7301F red                  13.3                          8.5
#:   #00D52B green                13.3                         13.3
#:   #1B9E77 Dark2 teal            3.7  FAIL                    3.7  FAIL
#:   #9DB9DE pale blue             5.9  FAIL                    5.9  FAIL
#: So "blue is the most visible overlay here" was an artefact of the dropped
#: percentile. Blue is kept anyway, for the reason below it never needed that claim
#: for: it is the arm colour, and a mask is now drawn as a translucent fill inside a
#: full-strength OUTLINE, so the boundary -- not the fill's separation from matrix
#: grey -- is what a reader reads it by. See OVERLAY_ALPHA.
#:
#: THE THREE-WAY OVERLAY was checked as a set, which it never had been: red against
#: green is the classic confusion and it is 17.0 at worst (deuteranopia), blue/red
#: 21.0, blue/green 32.5 -- all clear. Every "muted" green that would look calmer is
#: measurably worse here: #009E73 scores 4.2 on these greys, #1B9E77 3.7, #4DAF4A 9.3,
#: against #00D52B's 13.3, and the first two also bring red/green down to about 10.
MASK = ACCENT               # a binary stage output drawn over a greyscale micrograph
SKELETON = "#F0A202"        # a centreline drawn ON TOP of the mask: vs MASK 38.2
PAINT_CRACK = "#00D52B"     # the human's "this is crack": vs MASK 32.5
PAINT_NOTCRACK = "#D7301F"  # the human's "this is not crack": vs PAINT_CRACK 17.0

#: Red is the annotation layer in all three journals -- ROI rectangles and arrows, never
#: the mask itself. A red mask would collide with what a reader of these journals
#: expects, and red is reserved here for the same job.
ROI = "#D7301F"


#: HOW A MASK IS DRAWN OVER A MICROGRAPH, in two wrong ways before this one.
#: OPAQUE hid the thing the reader is asked to judge the mask against -- the crack
#: was a solid slab and its boundary could not be compared with the contrast under
#: it. ALPHA-BLENDED showed that contrast and cost the colour: a dark navy mixed
#: 55/45 with mid-grey is a desaturated slate, the plate read as muddy, and the key's
#: swatch no longer matched the panels it was a key to.
#: TINTING keeps both. The grey modulates the BRIGHTNESS of the key's colour and is
#: not mixed into its hue, so an overlaid pixel is exactly the key's colour where the
#: grey is mid-scale and runs darker or lighter either side of that. Measured as "can
#: a reader tell an overlaid pixel from the same pixel un-overlaid", worst case over
#: the corpus greys and all three CVDs: 7.8 opaque, 7.0 alpha-blended, 8.4 tinted.
#: The tint is the most visible of the three as well as the only one that keeps
#: both the texture and the hue, because at the dark end -- the case that binds,
#: and the case a dark mask on a dark grey always loses -- it runs darker than
#: the flat colour instead of toward the grey.
#: HOW FAR THE MICROGRAPH UNDER A MASK MAY SWING ITS BRIGHTNESS. The mask keeps
#: the key's exact colour where the grey under it is mid-scale, and runs darker
#: or lighter with the grey either side of that. 0.9 is enough for the grain
#: structure inside a detected region to read without the region stopping
#: looking like one flat colour.
OVERLAY_GAIN = 0.9
OVERLAY_EDGE_LW = 0.8


#: The matrix greys every overlay here is measured against: the 1/5/25/50/75/95/99
#: percentiles of the field the micrograph plates are drawn from. ALL of them.
CORPUS_GREYS = (85, 144, 154, 159, 164, 177, 247)

_CVD = {
    "protan": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216),
               (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413),
               (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602),
               (0.004733, 0.691367, 0.303900)),
}


def _oklab(srgb, kind=None):
    import numpy as _np
    c = _np.asarray(srgb, float)
    lin = _np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    if kind:
        lin = _np.clip(lin @ _np.array(_CVD[kind]).T, 0.0, 1.0)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = _np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = _np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = _np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return _np.stack([0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s_,
                      1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s_,
                      0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s_], -1)


def _dE(a_rgb, b_rgb, kind):
    import numpy as _np
    return 100.0 * float(_np.linalg.norm(_oklab(a_rgb, kind) - _oklab(b_rgb, kind)))


def cvd_separation(hexstr, greys=CORPUS_GREYS):
    """Smallest OKLab dE x100 from this colour to any matrix grey.

    Worst case over normal vision and Machado 2009 severity-1.0 protanopia,
    deuteranopia and tritanopia. Calibration from the colours already judged:
    3.7 is a colour that disappears into the matrix, 13.4 is one that does not.
    """
    import numpy as _np
    c = rgb(hexstr)
    return min(_dE(c, _np.array([g / 255.0] * 3), k)
               for g in greys for k in (None, "protan", "deutan", "tritan"))


def overlay_visibility(hexstr, gain=None, greys=CORPUS_GREYS):
    """Can a reader tell a pixel under this overlay from the same pixel without it?

    The question a tinted mask poses, which is not the one `cvd_separation` asks.
    A mask here is not mixed with the grey under it: the grey only modulates the
    colour's brightness, so the overlaid pixel is the key's colour scaled by
    1 + OVERLAY_GAIN * (grey - 0.5). Same units and the same worst case.
    """
    import numpy as _np
    c, g = _np.array(rgb(hexstr)), OVERLAY_GAIN if gain is None else gain
    out = []
    for grey in greys:
        base = _np.array([grey / 255.0] * 3)
        tinted = _np.clip(c * (1.0 + g * (grey / 255.0 - 0.5)), 0.0, 1.0)
        out += [_dE(tinted, base, k)
                for k in (None, "protan", "deutan", "tritan")]
    return min(out)


def rgb(hexstr):
    """#rrggbb -> (r, g, b) in 0..1, for writing a colour straight into an image array.

    An overlay is painted into the pixel array rather than drawn as an artist, so it
    needs floats, and the floats must come from the same token as every vector element
    of the same colour or the raster and the vector drift apart.
    """
    h = hexstr.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))



def use():
    """Apply the house style. Call once at the top of a plate module."""
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "font.size": BODY,
        "axes.labelsize": LABEL,
        "axes.titlesize": BODY,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": TICK,
        "axes.linewidth": 0.6,
        "axes.grid": False,
        # all four spines, which is the majority convention in these journals
        "axes.spines.top": True,
        "axes.spines.right": True,
        # ticks on all four sides, one direction chosen once for the whole paper
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.size": 1.7,
        "ytick.minor.size": 1.7,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.1,
        "lines.markersize": 4.0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        # Elsevier rejects Type 3; 42 embeds TrueType
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, letter, *, inside=False, color=None):
    """(a) at the panel corner.

    PLACEMENT IS A HOUSE CHOICE, NOT A VENUE RULE, and the two target venues disagree.
    Checked on the publishers' own image CDN: Jiao (Mater. Charact. 2026,
    10.1016/j.matchar.2026.116319) puts the letters outside, below, centred, for both its
    micrograph plate and its chart plate; Zheng (Eng. Fail. Anal. 2026,
    10.1016/j.engfailanal.2026.111235) puts a black letter on an opaque white patch inside
    the top-left of each micrograph. What both do, and what matters, is use ONE placement
    consistently through the paper.

    So: charts get the letter outside above-left, micrographs get Zheng's black-on-white
    patch inside, and nothing in the submission deviates from that pairing. The earlier
    white-letter-with-a-black-stroke form is dropped -- it is a screenshot-overlay look and
    neither venue uses it.
    """
    if inside:
        return ax.text(0.02, 0.98, f"({letter})", transform=ax.transAxes,
                       fontsize=PANEL, fontweight="bold", va="top", ha="left",
                       color=color or INK,
                       bbox=dict(facecolor="white", edgecolor="none",
                                 boxstyle="square,pad=0.22"))
    return ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontsize=PANEL,
                   fontweight="bold", va="bottom", ha="left", color=color or INK)


def micrograph(ax):
    """Strip a micrograph panel of every axes decoration.

    No spines, no ticks, no tick labels, no axis title. A micrograph is an image, and the
    pixel grid is not a measurement axis; the stage or specimen name belongs in the
    caption or beside the panel letter. Chart panels keep their full box.
    """
    ax.set_axis_off()


def save(fig, path, *, dpi=600, printed_width=PAGEW, vector=True):
    """Write the raster and the VECTOR, then check the type at the size it will print.

    Two outputs, because they serve different readers. The PNG at 600 dpi clears
    Elsevier's 500 dpi combination-art minimum and is what the draft embeds. The PDF is
    the one a production editor or a co-author actually wants: IOP states that vector EPS
    or PDF is preferred for anything that is not a photograph, and a vector file is the
    only form in which a figure stays EDITABLE -- every label, rule and bar can be
    adjusted in Illustrator or Inkscape without redrawing it.

    The type check has to run after the write: bbox trimming and page rescaling both
    happen outside the figure's own coordinates, and a floor applied there passes plates
    that reach the page at half scale.
    """
    import matplotlib.image as mpimg
    fig.savefig(path, dpi=dpi, facecolor="white")
    if vector:
        #: THE PDF NEEDS THE DPI TOO, and not passing it was a real defect rather than
        #: an omission of no consequence. A PDF is vector for everything DRAWN -- rules,
        #: type, patches -- but a micrograph is an imshow, and matplotlib embeds that as
        #: a raster whose pixel count is the panel's size in inches times the save dpi.
        #: With no dpi given it falls back to rcParams["figure.dpi"], which is 100, so
        #: every micrograph in every vector plate went in at 100 ppi: the detail panels
        #: of the flow chart were SEVENTY-ONE PIXELS SQUARE. The PNG beside them, saved
        #: at 600, held the same panels at 426.
        #:
        #: Nothing caught it because every check this project runs on a plate -- the
        #: type floor, the collision and off-sheet guards, the panel and tally controls
        #: -- reads the figure in inches or reads the PNG. None of them opens the PDF,
        #: and the PDF is the file a reader is told is the better one.
        fig.savefig(os.path.splitext(path)[0] + ".pdf", dpi=dpi, facecolor="white")
    sizes = [t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip()]
    plt.close(fig)
    saved_in = mpimg.imread(path).shape[1] / float(dpi)
    scale = printed_width / saved_in
    if sizes and min(sizes) * scale < FLOOR - 1e-9:
        raise SystemExit(
            f"{path}: smallest type prints at {min(sizes) * scale:.1f} pt (floor "
            f"{FLOOR}). Saved {saved_in:.2f} in, printed {printed_width:.2f} in, scale "
            f"{scale:.2f}. Relay the plate out at the printed width.")
    print(f"wrote {path} (+.pdf)  ({saved_in:.2f} in, {dpi} dpi, prints at {scale:.2f}x, "
          f"smallest type {min(sizes) * scale:.1f} pt)")
