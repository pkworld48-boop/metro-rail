import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from shapely.geometry import MultiPoint, LineString
import ezdxf
from ezdxf.enums import TextEntityAlignment
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import io

st.set_page_config(
    page_title="Shiv Ansh Infra - TS Vertical Excavation & Spot Level Engine",
    page_icon="🚇",
    layout="wide"
)

st.markdown("""
    <style>
    .main-header {font-size: 26px; font-weight: 700; color: #1B365D; margin-bottom: 0px;}
    .sub-header {font-size: 14px; color: #555555; margin-bottom: 20px;}
    </style>
    <div class="main-header">🚇 SHIV ANSH INFRA — TS Vertical Excavation & Spot Level Engine</div>
    <div class="sub-header">Same-Coordinate or Extra-Width OGL vs. After-Cutting • 90° Vertical Cut • Section-Wise Billing Qty Sheet</div>
""", unsafe_allow_html=True)

# --- Sample Template Data (P, N, E, Z, Code) ---
SAMPLE_OGL_CSV = """1,1000.000,2000.000,100.500,OGL
2,1000.000,2005.000,100.500,OGL
3,1000.000,2010.000,100.240,OGL
4,1000.000,2015.000,100.580,OGL
5,1000.000,2020.000,100.350,OGL
6,1005.000,2000.000,100.250,OGL
7,1005.000,2005.000,100.150,OGL
8,1005.000,2010.000,100.114,OGL
9,1005.000,2015.000,100.120,OGL
10,1005.000,2020.000,100.160,OGL
11,1010.000,2000.000,100.160,OGL
12,1010.000,2005.000,100.110,OGL
13,1010.000,2010.000,100.120,OGL
14,1010.000,2015.000,100.110,OGL
15,1010.000,2020.000,100.100,OGL
16,1015.000,2000.000,100.500,OGL
17,1015.000,2005.000,100.160,OGL
18,1015.000,2010.000,100.130,OGL
19,1015.000,2015.000,100.170,OGL
20,1015.000,2020.000,100.180,OGL
"""

SAMPLE_CUT_CSV = """101,1002.500,2002.500,97.500,CUT
102,1002.500,2007.500,95.190,CUT
103,1002.500,2012.500,98.000,CUT
104,1002.500,2017.500,96.180,CUT
105,1007.500,2002.500,96.500,CUT
106,1007.500,2007.500,96.190,CUT
107,1007.500,2012.500,96.130,CUT
108,1007.500,2017.500,97.500,CUT
109,1012.500,2002.500,97.500,CUT
110,1012.500,2007.500,97.500,CUT
111,1012.500,2012.500,97.500,CUT
112,1012.500,2017.500,97.500,CUT
"""

def load_pnezd_full(uploaded_file):
    df = pd.read_csv(uploaded_file, header=None, names=['Pt', 'N', 'E', 'Z', 'Code'])
    df = df[pd.to_numeric(df['N'], errors='coerce').notnull()].copy()
    df[['N', 'E', 'Z']] = df[['N', 'E', 'Z']].astype(float)
    df['Pt'] = df['Pt'].fillna('').astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    df['Code'] = df['Code'].fillna('').astype(str).str.strip().str.upper()
    return df

def build_safe_interpolator(pts_xy, z_vals):
    """Exact boundary और same-coordinate पॉइंट्स पर NaN से बचाने के लिए Linear + Edge Nearest Fallback"""
    tri = Delaunay(pts_xy)
    lin_interp = LinearNDInterpolator(tri, z_vals)
    near_interp = NearestNDInterpolator(pts_xy, z_vals)

    def safe_eval(x, y):
        res = lin_interp(x, y)
        if np.isscalar(res):
            return float(near_interp(x, y)) if np.isnan(res) else float(res)
        nan_mask = np.isnan(res)
        if np.any(nan_mask):
            x_arr = np.asarray(x)
            y_arr = np.asarray(y)
            res[nan_mask] = near_interp(x_arr[nan_mask], y_arr[nan_mask])
        return res

    return tri, safe_eval

def get_grid_offsets(width, grid_step):
    offs = list(np.arange(0.0, width, grid_step))
    if len(offs) == 0 or abs(offs[-1] - width) > 0.05:
        offs.append(width)
    else:
        offs[-1] = width
    return np.array(offs)

def get_chainage_stations(raw_df, chainage_step):
    min_n = float(raw_df['N'].min())
    max_n = float(raw_df['N'].max())
    unique_n = sorted(raw_df['N'].round(2).unique())
    if len(unique_n) >= 2 and abs((unique_n[1] - unique_n[0]) - chainage_step) < 0.05:
        n_start = unique_n[0]
    else:
        n_start = np.floor(min_n / chainage_step) * chainage_step
        if n_start < min_n - 0.05:
            n_start += chainage_step
    vals = list(np.arange(n_start, max_n + 0.05, chainage_step))
    return vals

# --- 1. Spot Level Plan Drawing Generator (AutoCAD DXF) ---
def generate_spot_level_dxf(raw_df, company_name, project_name, plan_title, chainage_step=5.0, text_scale=0.35):
    doc = ezdxf.new(dxfversion='R2010')
    msp = doc.modelspace()

    doc.layers.add("OUTER_BOUNDARY", color=7)
    doc.layers.add("GRID_LINES", color=8)
    doc.layers.add("POINT_MARKERS", color=3)
    doc.layers.add("POINT_IDS", color=4)
    doc.layers.add("SPOT_RL_LEVELS", color=2)
    doc.layers.add("CHAINAGE_LABELS", color=1)
    doc.layers.add("TITLE_BLOCK", color=7)

    pts = raw_df[['E', 'N']].values
    hull = MultiPoint(pts).convex_hull
    min_e, min_n, max_e, max_n = hull.bounds

    if hull.geom_type == 'Polygon':
        b_coords = list(hull.exterior.coords)
        msp.add_lwpolyline(b_coords, close=True, dxfattribs={'layer': 'OUTER_BOUNDARY', 'lineweight': 35})

    n_vals = get_chainage_stations(raw_df, chainage_step)
    mid_e = (min_e + max_e) / 2.0

    for nv in n_vals:
        msp.add_line((min_e - 1.5, nv), (max_e + 1.5, nv), dxfattribs={'layer': 'GRID_LINES'})
        lbl_txt = f"{nv:.0f}" if abs(nv - round(nv)) < 0.01 else f"{nv:.2f}"
        msp.add_text(
            lbl_txt,
            dxfattribs={'height': text_scale * 1.6, 'layer': 'CHAINAGE_LABELS'}
        ).set_placement((mid_e, nv + text_scale * 0.5), align=TextEntityAlignment.BOTTOM_CENTER)

    arm = text_scale * 0.45
    for _, row in raw_df.iterrows():
        e_val, n_val, z_val, pt_id = row['E'], row['N'], row['Z'], row['Pt']

        msp.add_line((e_val - arm, n_val), (e_val + arm, n_val), dxfattribs={'layer': 'POINT_MARKERS'})
        msp.add_line((e_val, n_val - arm), (e_val, n_val + arm), dxfattribs={'layer': 'POINT_MARKERS'})

        if pt_id:
            msp.add_text(
                pt_id,
                dxfattribs={'height': text_scale * 0.65, 'layer': 'POINT_IDS'}
            ).set_placement((e_val + arm * 1.2, n_val + arm * 0.4), align=TextEntityAlignment.BOTTOM_LEFT)

        msp.add_text(
            f"{z_val:.3f}",
            dxfattribs={'height': text_scale, 'layer': 'SPOT_RL_LEVELS'}
        ).set_placement((e_val + arm * 1.2, n_val - arm * 0.3), align=TextEntityAlignment.TOP_LEFT)

    pad_x = 8.0
    pad_y = 5.0
    bx1, by1 = min_e - pad_x, min_n - pad_y - 3.0
    bx2, by2 = max_e + pad_x, max_n + pad_y + 4.0
    box_w = bx2 - bx1

    msp.add_lwpolyline([(bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2)], close=True, dxfattribs={'layer': 'TITLE_BLOCK'})
    msp.add_line((bx1, by2 - 3.0), (bx2, by2 - 3.0), dxfattribs={'layer': 'TITLE_BLOCK'})

    header_str = f"{company_name.upper()} | {project_name} - {plan_title}"
    title_h = min(text_scale * 1.6, (box_w * 0.85) / max(len(header_str) * 0.65, 1))
    msp.add_text(
        header_str,
        dxfattribs={'height': title_h, 'layer': 'TITLE_BLOCK'}
    ).set_placement(((bx1 + bx2) / 2.0, by2 - 1.5), align=TextEntityAlignment.MIDDLE_CENTER)

    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode('utf-8')

# --- 2. Spot Level Plan Drawing Generator (Print-Ready PDF) ---
def generate_spot_level_pdf(raw_df, company_name, project_name, plan_title, chainage_step=5.0):
    buf = io.BytesIO()
    pts = raw_df[['E', 'N']].values
    hull = MultiPoint(pts).convex_hull
    min_e, min_n, max_e, max_n = hull.bounds

    span_e = max(max_e - min_e, 5.0)
    span_n = max(max_n - min_n, 5.0)
    figsize = (8.27, 11.69) if span_n >= span_e else (11.69, 8.27)

    fig, ax = plt.subplots(figsize=figsize)

    if hull.geom_type == 'Polygon':
        hx, hy = hull.exterior.xy
        ax.plot(hx, hy, 'k-', linewidth=1.8, label='Survey Boundary')

    n_vals = get_chainage_stations(raw_df, chainage_step)
    mid_e = (min_e + max_e) / 2.0
    for nv in n_vals:
        ax.axhline(nv, color='gray', linestyle='-.', linewidth=0.6, alpha=0.6)
        lbl_txt = f" {nv:.0f} " if abs(nv - round(nv)) < 0.01 else f" {nv:.2f} "
        ax.text(
            mid_e, nv, lbl_txt, fontsize=8.5, fontweight='bold', color='#1B365D',
            ha='center', va='bottom', bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='none', alpha=0.8)
        )

    ax.plot(raw_df['E'], raw_df['N'], 'k+', markersize=4, markeredgewidth=0.8)

    dx = span_e * 0.012
    dy = span_n * 0.006
    font_rl = 5.8 if len(raw_df) > 80 else 7.0
    font_pt = 4.8 if len(raw_df) > 80 else 5.8

    for _, row in raw_df.iterrows():
        e_v, n_v, z_v, pt_id = row['E'], row['N'], row['Z'], row['Pt']
        if pt_id:
            ax.text(e_v + dx, n_v + dy, pt_id, fontsize=font_pt, color='#555555', ha='left', va='bottom')
        ax.text(e_v + dx, n_v - dy, f"{z_v:.3f}", fontsize=font_rl, fontweight='bold', color='black', ha='left', va='top')

    ax.set_xlim(min_e - span_e * 0.08, max_e + span_e * 0.14)
    ax.set_ylim(min_n - span_n * 0.06, max_n + span_n * 0.06)
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.35)
    ax.set_xlabel("Easting (m)", fontsize=8)
    ax.set_ylabel("Northing (m)", fontsize=8)
    ax.tick_params(labelsize=7)

    ax.set_title(
        f"{company_name.upper()} — {project_name}\n{plan_title} (Total Points: {len(raw_df)} | Interval: {chainage_step:.0f}m)",
        fontsize=10.5, fontweight='bold', pad=10
    )

    plt.tight_layout()
    with PdfPages(buf) as pdf:
        pdf.savefig(fig, dpi=300)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

# --- 3. Formatted Excel Quantity Sheet ---
def generate_formatted_excel(sec_df, sections_list, company_name, project_name, axis_lbl, toe_offset, total_area, avg_depth, final_vol, grid_step):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        wb = writer.book
        ws = wb.create_sheet(title="Quantity_Sheet", index=0)
        if "Sheet" in wb.sheetnames:
            del wb["Sheet"]

        title_font = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
        sub_font = Font(name="Calibri", size=11, bold=True, color="1B365D")
        meta_font = Font(name="Calibri", size=10, bold=False, color="222222")
        hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        data_font = Font(name="Calibri", size=10, color="000000")
        tot_font = Font(name="Calibri", size=11, bold=True, color="1B365D")

        navy_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
        sub_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
        tot_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
        zebra_fill = PatternFill(start_color="F9FAFC", end_color="F9FAFC", fill_type="solid")

        thin_side = Side(style='thin', color='888888')
        thick_bottom = Side(style='double', color='1B365D')
        grid_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
        tot_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thick_bottom)

        ws.merge_cells("A1:H1")
        ws["A1"] = company_name.upper()
        ws["A1"].font = title_font
        ws["A1"].fill = navy_fill
        ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 28

        ws.merge_cells("A2:H2")
        ws["A2"] = f"EARTHWORK EXCAVATION QUANTITY SHEET — {project_name}"
        ws["A2"].font = sub_font
        ws["A2"].fill = sub_fill
        ws["A2"].alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[2].height = 22

        ws.merge_cells("A3:D3")
        ws["A3"] = f"Section Direction: Along {axis_lbl} | Interval: {grid_step:.2f} m"
        ws["A3"].font = meta_font
        ws.merge_cells("E3:H3")
        ws["E3"] = f"Cut Type: Vertical Cut (Toe = {toe_offset:.2f} m) | Plan Area: {total_area:,.2f} m²"
        ws["E3"].font = meta_font
        ws["E3"].alignment = Alignment(horizontal="right")
        ws.row_dimensions[3].height = 19

        headers = [
            "S. No.",
            f"{axis_lbl} Station (m)",
            "Section Width (m)",
            "Cut Area (m²)",
            "Mean Area (m²)",
            "Interval / Length (m)",
            "Excavated Qty (m³)",
            "Cumulative Qty (m³)"
        ]
        hdr_row = 5
        ws.row_dimensions[hdr_row].height = 26
        for col_idx, h_text in enumerate(headers, start=1):
            cell = ws.cell(row=hdr_row, column=col_idx, value=h_text)
            cell.font = hdr_font
            cell.fill = navy_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = grid_border

        curr_row = hdr_row + 1
        for idx, r in sec_df.iterrows():
            ws.row_dimensions[curr_row].height = 20
            row_vals = [
                int(r["S. No."]),
                float(r[f"{axis_lbl} Station (m)"]),
                float(r["Section Width (m)"]),
                float(r["Cut Area (m²)"]),
                float(r["Mean Area (m²)"]),
                float(r["Interval (m)"]),
                float(r["Section Volume (m³)"]),
                float(r["Cumulative Volume (m³)"])
            ]
            for col_idx, val in enumerate(row_vals, start=1):
                c = ws.cell(row=curr_row, column=col_idx, value=val)
                c.font = data_font
                c.border = grid_border
                if idx % 2 == 1:
                    c.fill = zebra_fill
                if col_idx == 1:
                    c.alignment = Alignment(horizontal="center", vertical="center")
                    c.number_format = "0"
                elif col_idx in [2, 3, 6]:
                    c.alignment = Alignment(horizontal="right", vertical="center")
                    c.number_format = "0.00"
                else:
                    c.alignment = Alignment(horizontal="right", vertical="center")
                    c.number_format = "#,##0.000"
            curr_row += 1

        ws.row_dimensions[curr_row].height = 24
        ws.merge_cells(start_row=curr_row, start_column=1, end_row=curr_row, end_column=5)
        tot_lbl_cell = ws.cell(row=curr_row, column=1, value="GRAND TOTAL EXCAVATION QUANTITY")
        tot_lbl_cell.font = tot_font
        tot_lbl_cell.fill = tot_fill
        tot_lbl_cell.alignment = Alignment(horizontal="right", vertical="center")

        for c_i in range(1, 9):
            ws.cell(row=curr_row, column=c_i).fill = tot_fill
            ws.cell(row=curr_row, column=c_i).border = tot_border

        tot_len_cell = ws.cell(row=curr_row, column=6, value=round(float(sec_df["Interval (m)"].sum()), 2))
        tot_len_cell.font = tot_font
        tot_len_cell.number_format = "0.00"
        tot_len_cell.alignment = Alignment(horizontal="right", vertical="center")

        tot_vol_cell = ws.cell(row=curr_row, column=7, value=round(float(final_vol), 3))
        tot_vol_cell.font = tot_font
        tot_vol_cell.number_format = "#,##0.000"
        tot_vol_cell.alignment = Alignment(horizontal="right", vertical="center")

        cum_end_cell = ws.cell(row=curr_row, column=8, value=round(float(final_vol), 3))
        cum_end_cell.font = tot_font
        cum_end_cell.number_format = "#,##0.000"
        cum_end_cell.alignment = Alignment(horizontal="right", vertical="center")

        sign_row = curr_row + 3
        ws.row_dimensions[sign_row].height = 20
        ws.cell(row=sign_row, column=1, value="Prepared By (Surveyor)").font = sub_font
        ws.cell(row=sign_row, column=4, value=f"Checked By ({company_name})").font = sub_font
        ws.cell(row=sign_row, column=7, value="Approved By (Client / PMC)").font = sub_font

        col_widths = [9, 18, 18, 16, 16, 20, 20, 22]
        for i, w in enumerate(col_widths, start=1):
            ws.column_dimensions[get_column_letter(i)].width = w

        lvl_rows = []
        for sec in sections_list:
            st_val = sec['station']
            width = sec['dist'][-1]
            g_offs = get_grid_offsets(width, grid_step)
            g_ogl = np.interp(g_offs, sec['dist'], sec['ogl'])
            g_cut = np.interp(g_offs, sec['dist'], sec['cut'])
            for d_v, o_v, c_v in zip(g_offs, g_ogl, g_cut):
                lvl_rows.append({
                    f"{axis_lbl} Station (m)": round(st_val, 2),
                    "Offset / Dist (m)": round(float(d_v), 2),
                    "OGL RL (m)": round(float(o_v), 3),
                    "After-Cut RL (m)": round(float(c_v), 3),
                    "Cut Depth (m)": round(float(max(o_v - c_v, 0.0)), 3)
                })
        if lvl_rows:
            lvl_df = pd.DataFrame(lvl_rows)
            lvl_df.to_excel(writer, index=False, sheet_name="Section_Grid_Levels")
            ws2 = writer.sheets["Section_Grid_Levels"]
            for col_i in range(1, 6):
                ws2.column_dimensions[get_column_letter(col_i)].width = 20

    buf.seek(0)
    return buf.getvalue()

# --- 4. Cross-Sections PDF & DXF ---
def generate_grid_pdf(sections_list, company_name, project_name, axis_label, toe_offset, grid_step):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for i in range(0, len(sections_list), 2):
            fig, axes = plt.subplots(2, 1, figsize=(11.69, 8.27))
            fig.suptitle(
                f"{company_name} — {project_name} | Vertical Excavation Cross-Sections (Toe = {toe_offset:.2f}m)",
                fontsize=11.5, fontweight='bold', y=0.98
            )

            for idx in range(2):
                ax = axes[idx]
                if i + idx >= len(sections_list):
                    ax.axis('off')
                    continue

                sec = sections_list[i + idx]
                dist_arr = sec['dist']
                ogl_arr = sec['ogl']
                cut_arr = sec['cut']
                area = sec['area']
                station = sec['station']
                width = dist_arr[-1]

                grid_offs = get_grid_offsets(width, grid_step)
                grid_ogl = np.interp(grid_offs, dist_arr, ogl_arr)
                grid_cut = np.interp(grid_offs, dist_arr, cut_arr)
                grid_depth = np.maximum(grid_ogl - grid_cut, 0.0)

                min_rl = min(np.nanmin(ogl_arr), np.nanmin(cut_arr))
                max_rl = max(np.nanmax(ogl_arr), np.nanmax(cut_arr))
                datum = np.floor(min_rl - 1.0)
                top_tick = np.ceil(max_rl * 2.0) / 2.0

                ax.plot([dist_arr[0], dist_arr[0]], [ogl_arr[0], cut_arr[0]], 'b-', linewidth=1.6)
                ax.plot([dist_arr[-1], dist_arr[-1]], [ogl_arr[-1], cut_arr[-1]], 'b-', linewidth=1.6)

                ax.plot(dist_arr, ogl_arr, 'r-', linewidth=1.4)
                ax.plot(grid_offs, grid_ogl, 'ro', markersize=4.5, label='OGL (Pre-Work)')

                ax.plot(dist_arr, cut_arr, 'b-', linewidth=1.4)
                ax.plot(grid_offs, grid_cut, 'bs', markersize=4.5, label='After-Cutting (Bed)')

                ax.fill_between(
                    dist_arr, ogl_arr, cut_arr,
                    where=(ogl_arr >= cut_arr), color='salmon', alpha=0.35,
                    label=f'Excavated Area: {area:.2f} m²'
                )

                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)

                ax.set_ylim(bottom=datum, top=top_tick + 0.8)
                ax.set_yticks(np.arange(datum, top_tick + 0.01, 0.5))
                ax.set_title(
                    f"{axis_label}: {station:.2f} m  |  Datum: {datum:.2f} m  |  Cut Area: {area:.3f} m²",
                    fontsize=9.5, fontweight='bold', pad=10
                )
                ax.set_ylabel("RL (m)", fontsize=8)
                ax.grid(True, linestyle=':', alpha=0.5)
                ax.legend(loc='upper right', fontsize=8, ncol=3, framealpha=0.9)

                d_lbl = [f"{d:.2f}" for d in grid_offs]
                o_lbl = [f"{z:.2f}" for z in grid_ogl]
                c_lbl = [f"{z:.2f}" for z in grid_cut]
                diff_lbl = [f"{dp:.2f}" for dp in grid_depth]

                tbl = ax.table(
                    cellText=[d_lbl, o_lbl, c_lbl, diff_lbl],
                    rowLabels=["Dist (m)", "OGL (m)", "Cut RL (m)", "Depth (m)"],
                    loc='bottom', bbox=[0.0, -0.40, 1.0, 0.30]
                )
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(7.5 if len(grid_offs) <= 12 else 6.0)
                ax.set_xticks([])

            plt.tight_layout(rect=[0.04, 0.05, 0.98, 0.95])
            plt.subplots_adjust(hspace=0.62)
            pdf.savefig(fig)
            plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

def generate_grid_dxf(ogl_df, cut_df, pit_poly, tri_ogl, tri_cut, eval_ogl, eval_cut, sections_list, company_name, project_name, grid_step):
    doc = ezdxf.new(dxfversion='R2010')
    msp = doc.modelspace()

    doc.layers.add("OGL_3D_TIN", color=1)
    doc.layers.add("AFTER_CUT_3D_TIN", color=3)
    doc.layers.add("VERTICAL_WALL_3D", color=4)
    doc.layers.add("SECTION_TABLE", color=8)
    doc.layers.add("SECTION_OUTER_BOX", color=7)
    doc.layers.add("VERTICAL_SCALE", color=8)
    doc.layers.add("TEXT_LABELS", color=2)
    doc.layers.add("LEVEL_VALUES", color=7)

    pts_o = ogl_df[['E', 'N', 'Z']].values
    for s in tri_ogl.simplices:
        msp.add_3dface(
            [tuple(pts_o[s[0]]), tuple(pts_o[s[1]]), tuple(pts_o[s[2]]), tuple(pts_o[s[2]])],
            dxfattribs={'layer': 'OGL_3D_TIN'}
        )

    pts_c = cut_df[['E', 'N', 'Z']].values
    for s in tri_cut.simplices:
        msp.add_3dface(
            [tuple(pts_c[s[0]]), tuple(pts_c[s[1]]), tuple(pts_c[s[2]]), tuple(pts_c[s[2]])],
            dxfattribs={'layer': 'AFTER_CUT_3D_TIN'}
        )

    coords = list(pit_poly.exterior.coords)
    for i in range(len(coords) - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        z1b, z2b = float(eval_cut(x1, y1)), float(eval_cut(x2, y2))
        z1t, z2t = float(eval_ogl(x1, y1)), float(eval_ogl(x2, y2))
        if not any(np.isnan([z1b, z2b, z1t, z2t])):
            msp.add_3dface(
                [(x1, y1, z1b), (x2, y2, z2b), (x2, y2, z2t), (x1, y1, z1t)],
                dxfattribs={'layer': 'VERTICAL_WALL_3D'}
            )

    base_x_start = ogl_df['E'].max() + 30.0
    base_y_start = ogl_df['N'].max()
    cols = 2
    x_spacing = 64.0
    y_spacing = 36.0

    for idx, sec in enumerate(sections_list):
        r_idx, c_idx = idx // cols, idx % cols
        bx = base_x_start + c_idx * x_spacing
        by = base_y_start - r_idx * y_spacing

        dist_arr, ogl_arr, cut_arr = sec['dist'], sec['ogl'], sec['cut']
        width = dist_arr[-1]
        max_rl = max(np.nanmax(ogl_arr), np.nanmax(cut_arr))
        min_rl = min(np.nanmin(ogl_arr), np.nanmin(cut_arr))
        datum = np.floor(min_rl - 1.0)
        top_scale_rl = np.ceil(max_rl * 2.0) / 2.0

        o_pts = [(bx + d, by + (z - datum)) for d, z in zip(dist_arr, ogl_arr)]
        c_pts = [(bx + d, by + (z - datum)) for d, z in zip(dist_arr, cut_arr)]
        msp.add_lwpolyline(o_pts, dxfattribs={'layer': 'OGL_3D_TIN'})
        msp.add_lwpolyline(c_pts, dxfattribs={'layer': 'AFTER_CUT_3D_TIN'})
        msp.add_line(o_pts[0], c_pts[0], dxfattribs={'layer': 'VERTICAL_WALL_3D'})
        msp.add_line(o_pts[-1], c_pts[-1], dxfattribs={'layer': 'VERTICAL_WALL_3D'})

        axis_x = bx - 0.65
        y_axis_top = by + (top_scale_rl - datum)
        msp.add_line((axis_x, by), (axis_x, y_axis_top), dxfattribs={'layer': 'VERTICAL_SCALE'})

        rl_ticks = np.arange(datum, top_scale_rl + 0.01, 0.5)
        for rl_val in rl_ticks:
            y_pos = by + (rl_val - datum)
            msp.add_line((axis_x - 0.25, y_pos), (axis_x, y_pos), dxfattribs={'layer': 'VERTICAL_SCALE'})
            msp.add_text(
                f"{rl_val:.2f}",
                dxfattribs={'height': 0.22, 'layer': 'LEVEL_VALUES'}
            ).set_placement((axis_x - 0.35, y_pos), align=TextEntityAlignment.MIDDLE_RIGHT)

        label_col_w = 3.8
        row_h = 2.2
        num_rows = 4
        table_bottom = by - (num_rows * row_h)
        x_left = bx - label_col_w
        x_right = bx + width

        for r in range(num_rows + 1):
            y_line = by - (r * row_h)
            msp.add_line((x_left, y_line), (x_right, y_line), dxfattribs={'layer': 'SECTION_TABLE'})

        msp.add_line((x_left, by), (x_left, table_bottom), dxfattribs={'layer': 'SECTION_TABLE'})
        msp.add_line((bx, by), (bx, table_bottom), dxfattribs={'layer': 'SECTION_TABLE'})
        msp.add_line((x_right, by), (x_right, table_bottom), dxfattribs={'layer': 'SECTION_TABLE'})

        row_names = ["DIST (m)", "OGL (m)", "CUT (m)", "DEPTH (m)"]
        for r, r_name in enumerate(row_names):
            y_mid = by - (r * row_h) - (row_h / 2.0)
            msp.add_text(
                r_name,
                dxfattribs={'height': 0.32, 'layer': 'TEXT_LABELS'}
            ).set_placement((x_left + label_col_w / 2.0, y_mid), align=TextEntityAlignment.MIDDLE_CENTER)

        sample_dists = get_grid_offsets(width, grid_step)
        for d_val in sample_dists:
            o_val = float(np.interp(d_val, dist_arr, ogl_arr))
            c_val = float(np.interp(d_val, dist_arr, cut_arr))
            dep_val = max(o_val - c_val, 0.0)
            x_pos = bx + d_val

            msp.add_line((x_pos, by), (x_pos, table_bottom), dxfattribs={'layer': 'SECTION_TABLE'})

            if abs(d_val - width) < 0.05:
                txt_x = x_pos - 0.35
            else:
                txt_x = x_pos + 0.35

            vals = [f"{d_val:.2f}", f"{o_val:.2f}", f"{c_val:.2f}", f"{dep_val:.2f}"]
            for r, val_str in enumerate(vals):
                y_mid = by - (r * row_h) - (row_h / 2.0)
                msp.add_text(
                    val_str,
                    dxfattribs={'height': 0.26, 'rotation': 90, 'layer': 'LEVEL_VALUES'}
                ).set_placement((txt_x, y_mid), align=TextEntityAlignment.MIDDLE_CENTER)

        pad_x = 2.2
        pad_top = 2.2
        title_strip_h = 1.6

        box_x1 = x_left - pad_x
        box_x2 = x_right + pad_x
        box_y_top = y_axis_top + pad_top
        box_y_title_div = table_bottom - 0.4
        box_y_bot = box_y_title_div - title_strip_h

        outer_pts = [
            (box_x1, box_y_bot),
            (box_x2, box_y_bot),
            (box_x2, box_y_top),
            (box_x1, box_y_top)
        ]
        msp.add_lwpolyline(outer_pts, close=True, dxfattribs={'layer': 'SECTION_OUTER_BOX'})
        msp.add_line((box_x1, box_y_title_div), (box_x2, box_y_title_div), dxfattribs={'layer': 'SECTION_OUTER_BOX'})

        title_y_mid = (box_y_title_div + box_y_bot) / 2.0
        title_x_mid = (box_x1 + box_x2) / 2.0
        msp.add_text(
            f"SEC: {sec['station']:.2f}m  |  DATUM: {datum:.2f}m  |  CUT AREA: {sec['area']:.3f} m2",
            dxfattribs={'height': 0.42, 'layer': 'TEXT_LABELS'}
        ).set_placement((title_x_mid, title_y_mid), align=TextEntityAlignment.MIDDLE_CENTER)

    msp.add_text(
        f"{company_name} - {project_name}",
        dxfattribs={'height': 0.9, 'layer': 'TEXT_LABELS'}
    ).set_placement((ogl_df['E'].min(), ogl_df['N'].max() + 3.5))

    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode('utf-8')

# --- Sidebar Inputs ---
with st.sidebar:
    st.header("⚙️ Project & Survey Settings")
    company_name = st.text_input("Company Name", value="SHIV ANSH INFRA")
    project_name = st.text_input("Site / Metro Box Name", value="Metro Excavation Site")
    
    section_interval = st.number_input("Grid & Section Interval (m)", min_value=1.0, max_value=50.0, value=5.0, step=1.0)
    chainage_step = st.number_input("Spot Plan Chainage Label Step (m)", min_value=1.0, max_value=100.0, value=5.0, step=1.0)
    slice_direction = st.radio(
        "Section Slicing Direction",
        ["Along Northing (Y-Axis Sections)", "Along Easting (X-Axis Sections)"],
        help="जिस दिशा में 5-5 मीटर पर क्रॉस-सेक्शन ड्रॉइंग काटनी है वह चुनें।"
    )
    toe_offset = st.number_input(
        "Side Toe / Slope Buffer (m)", min_value=0.0, max_value=10.0, value=0.0, step=0.1,
        help="0.00 m = खड़ी कटिंग (Bottom का आखिरी पॉइंट ही Top का एंडपॉइंट होगा)।"
    )

    st.divider()
    st.subheader("📥 Download Data Templates")
    t1, t2 = st.columns(2)
    with t1:
        st.download_button(
            "📄 OGL Template",
            SAMPLE_OGL_CSV.encode('utf-8'),
            file_name="Template_OGL_PNEZD.csv",
            mime="text/csv",
            use_container_width=True,
            help="PNEZD (Point, Northing, Easting, RL, Code) सैंपल फॉर्मेट डाउनलोड करें"
        )
    with t2:
        st.download_button(
            "📄 Cut Template",
            SAMPLE_CUT_CSV.encode('utf-8'),
            file_name="Template_AfterCut_PNEZD.csv",
            mime="text/csv",
            use_container_width=True,
            help="After-Cutting का सैंपल फॉर्मेट डाउनलोड करें"
        )

    st.divider()
    ogl_file = st.file_uploader("1️⃣ Upload Single OGL File (PNEZD)", type=['csv', 'txt'])
    cut_file = st.file_uploader("2️⃣ Upload Single After-Cutting File (PNEZD)", type=['csv', 'txt'])

# --- Main Processing ---
if ogl_file and cut_file:
    try:
        ogl_raw = load_pnezd_full(ogl_file)
        cut_raw = load_pnezd_full(cut_file)

        ogl_df = ogl_raw.groupby(['E', 'N'], as_index=False)['Z'].mean()
        cut_df = cut_raw.groupby(['E', 'N'], as_index=False)['Z'].mean()

        if len(ogl_df) < 3 or len(cut_df) < 3:
            st.error("दोनों फाइलों में कम से कम 3 पॉइंट्स होना जरूरी है!")
        else:
            pts_ogl = ogl_df[['E', 'N']].values
            pts_cut = cut_df[['E', 'N']].values

            tri_ogl, eval_ogl = build_safe_interpolator(pts_ogl, ogl_df['Z'].values)
            tri_cut, eval_cut = build_safe_interpolator(pts_cut, cut_df['Z'].values)

            cut_hull = MultiPoint(pts_cut).convex_hull
            excav_poly = cut_hull.buffer(toe_offset) if toe_offset > 0 else cut_hull
            ogl_hull_tol = MultiPoint(pts_ogl).convex_hull.buffer(1e-4)
            valid_poly = excav_poly.intersection(ogl_hull_tol)

            if valid_poly.is_empty or valid_poly.area <= 0:
                st.warning("OGL और After-Cutting फाइलों के कोऑर्डिनेट्स (Easting/Northing) आपस में मैच नहीं हो रहे हैं!")
            else:
                sub_step = 0.10
                min_x, min_y, max_x, max_y = valid_poly.bounds
                gx = np.arange(min_x, max_x + sub_step/2, sub_step)
                gy = np.arange(min_y, max_y + sub_step/2, sub_step)
                GX, GY = np.meshgrid(gx, gy)

                Z_top = eval_ogl(GX, GY)
                Z_bot = eval_cut(GX, GY)
                depth = np.maximum(Z_top - Z_bot, 0.0)
                cut_mask = depth > 0

                total_area = float(valid_poly.area)

                sections_list = []
                sec_rows = []
                prev_st, prev_area = None, 0.0
                cum_vol = 0.0

                if "Northing" in slice_direction:
                    start_edge, end_edge = min_y, max_y
                    axis_lbl = "Northing"
                else:
                    start_edge, end_edge = min_x, max_x
                    axis_lbl = "Easting"

                stations = list(np.arange(start_edge, end_edge, section_interval))
                if len(stations) == 0 or abs(stations[-1] - end_edge) > 0.05:
                    stations.append(end_edge)

                for idx_s, st_val in enumerate(stations, start=1):
                    query_val = st_val
                    if abs(st_val - start_edge) < 1e-6:
                        query_val = start_edge + 1e-4
                    elif abs(st_val - end_edge) < 1e-6:
                        query_val = end_edge - 1e-4

                    if axis_lbl == "Northing":
                        line = LineString([(min_x - 1, query_val), (max_x + 1, query_val)])
                    else:
                        line = LineString([(query_val, min_y - 1), (query_val, max_y + 1)])

                    clipped = line.intersection(valid_poly)
                    if clipped.is_empty or clipped.length < 0.2:
                        continue

                    if clipped.geom_type == 'MultiLineString':
                        clipped = max(clipped.geoms, key=lambda g: g.length)

                    seg_len = clipped.length
                    n_pts = max(int(seg_len / 0.20) + 1, 5)
                    dists = np.linspace(0, seg_len, n_pts)
                    sample_pts = [clipped.interpolate(d) for d in dists]

                    xs = np.array([p.x for p in sample_pts])
                    ys = np.array([p.y for p in sample_pts])

                    o_clean = eval_ogl(xs, ys)
                    c_clean = eval_cut(xs, ys)
                    d_clean = dists - dists[0]

                    diff_clean = np.maximum(o_clean - c_clean, 0.0)
                    sec_area = float(np.trapezoid(diff_clean, d_clean))

                    if prev_st is not None:
                        interval = st_val - prev_st
                        mean_area = (prev_area + sec_area) / 2.0
                        sec_vol = mean_area * interval
                    else:
                        interval = 0.0
                        mean_area = 0.0
                        sec_vol = 0.0

                    cum_vol += sec_vol

                    sections_list.append({
                        'station': round(float(st_val), 2), 'dist': d_clean,
                        'ogl': o_clean, 'cut': c_clean, 'area': sec_area
                    })
                    sec_rows.append({
                        "S. No.": idx_s,
                        f"{axis_lbl} Station (m)": round(float(st_val), 2),
                        "Section Width (m)": round(float(d_clean[-1]), 2),
                        "Cut Area (m²)": round(sec_area, 3),
                        "Mean Area (m²)": round(mean_area, 3),
                        "Interval (m)": round(float(interval), 2),
                        "Section Volume (m³)": round(sec_vol, 3),
                        "Cumulative Volume (m³)": round(cum_vol, 3)
                    })
                    prev_st, prev_area = float(st_val), sec_area

                sec_df = pd.DataFrame(sec_rows)
                final_vol = float(sec_df["Section Volume (m³)"].sum()) if not sec_df.empty else 0.0
                avg_depth = (final_vol / total_area) if total_area > 0 else 0.0

                k1, k2, k3 = st.columns(3)
                k1.metric("Excavated Plan Area", f"{total_area:,.2f} m²")
                k2.metric("Average Cut Depth", f"{avg_depth:,.3f} m")
                k3.metric("Total Excavated Volume", f"{final_vol:,.3f} m³")

                st.subheader("📥 1. Billing Qty Sheet & Cross-Section Drawings")
                d1, d2, d3 = st.columns(3)

                with d1:
                    if not sec_df.empty:
                        excel_bytes = generate_formatted_excel(
                            sec_df, sections_list, company_name, project_name,
                            axis_lbl, toe_offset, total_area, avg_depth, final_vol, section_interval
                        )
                        st.download_button(
                            "📊 Download Billing Qty Sheet (.XLSX)", excel_bytes,
                            f"{project_name.replace(' ', '_')}_Qty_Sheet.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True
                        )

                with d2:
                    if sections_list:
                        pdf_bytes = generate_grid_pdf(sections_list, company_name, project_name, axis_lbl, toe_offset, section_interval)
                        st.download_button(
                            "📄 Download All 5m Sections (.PDF)", pdf_bytes,
                            f"{project_name.replace(' ', '_')}_Sections.pdf",
                            "application/pdf", use_container_width=True
                        )

                with d3:
                    dxf_bytes = generate_grid_dxf(ogl_df, cut_df, valid_poly, tri_ogl, tri_cut, eval_ogl, eval_cut, sections_list, company_name, project_name, section_interval)
                    st.download_button(
                        "📐 Download 3D TIN + Sections (.DXF)", dxf_bytes,
                        f"{project_name.replace(' ', '_')}_3D_Sections.dxf",
                        "application/dxf", use_container_width=True
                    )

                st.subheader("🗺️ 2. Client Spot-Level Plan Reports (Separate OGL & After-Cutting)")
                s1, s2, s3, s4 = st.columns(4)

                with s1:
                    ogl_spot_pdf = generate_spot_level_pdf(
                        ogl_raw, company_name, project_name, "REPORT 1: PRE-WORK OGL SPOT LEVELS PLAN", chainage_step
                    )
                    st.download_button(
                        "📄 1A. OGL Spot Plan (.PDF)", ogl_spot_pdf,
                        f"{project_name.replace(' ', '_')}_1_OGL_Spot_Plan.pdf",
                        "application/pdf", use_container_width=True
                    )

                with s2:
                    ogl_spot_dxf = generate_spot_level_dxf(
                        ogl_raw, company_name, project_name, "REPORT 1: PRE-WORK OGL SPOT LEVELS PLAN", chainage_step
                    )
                    st.download_button(
                        "📐 1B. OGL Spot Plan (.DXF)", ogl_spot_dxf,
                        f"{project_name.replace(' ', '_')}_1_OGL_Spot_Plan.dxf",
                        "application/dxf", use_container_width=True
                    )

                with s3:
                    cut_spot_pdf = generate_spot_level_pdf(
                        cut_raw, company_name, project_name, "REPORT 2: POST-WORK AFTER-CUTTING SPOT LEVELS PLAN", chainage_step
                    )
                    st.download_button(
                        "📄 2A. After-Cut Spot Plan (.PDF)", cut_spot_pdf,
                        f"{project_name.replace(' ', '_')}_2_AfterCut_Spot_Plan.pdf",
                        "application/pdf", use_container_width=True
                    )

                with s4:
                    cut_spot_dxf = generate_spot_level_dxf(
                        cut_raw, company_name, project_name, "REPORT 2: POST-WORK AFTER-CUTTING SPOT LEVELS PLAN", chainage_step
                    )
                    st.download_button(
                        "📐 2B. After-Cut Spot Plan (.DXF)", cut_spot_dxf,
                        f"{project_name.replace(' ', '_')}_2_AfterCut_Spot_Plan.dxf",
                        "application/dxf", use_container_width=True
                    )

                tab1, tab2, tab3, tab4 = st.tabs([
                    "📊 Section-Wise Quantity Sheet",
                    "🗺️ OGL vs. After-Cut Spot Plans",
                    "🌡️ Depth Heatmap",
                    "📈 Cross-Section Viewer"
                ])

                with tab1:
                    if not sec_df.empty:
                        tot_display = pd.DataFrame([{
                            "S. No.": "TOTAL",
                            f"{axis_lbl} Station (m)": "-",
                            "Section Width (m)": "-",
                            "Cut Area (m²)": "-",
                            "Mean Area (m²)": "-",
                            "Interval (m)": round(float(sec_df["Interval (m)"].sum()), 2),
                            "Section Volume (m³)": round(final_vol, 3),
                            "Cumulative Volume (m³)": round(final_vol, 3)
                        }])
                        st.dataframe(pd.concat([sec_df, tot_display], ignore_index=True), use_container_width=True, hide_index=True)

                with tab2:
                    fig_sp, (ax_o, ax_c) = plt.subplots(1, 2, figsize=(13, 5.5))
                    ax_o.plot(ogl_raw['E'], ogl_raw['N'], 'r+', markersize=5)
                    for _, r in ogl_raw.iterrows():
                        ax_o.text(r['E'] + 0.2, r['N'], f"{r['Z']:.3f}", fontsize=6.5, color='darkred')
                    ax_o.set_title("Report 1: OGL Spot Levels Plan")
                    ax_o.set_xlabel("Easting (m)")
                    ax_o.set_ylabel("Northing (m)")
                    ax_o.set_aspect('equal')
                    ax_o.grid(True, linestyle=':', alpha=0.5)

                    ax_c.plot(cut_raw['E'], cut_raw['N'], 'b+', markersize=5)
                    for _, r in cut_raw.iterrows():
                        ax_c.text(r['E'] + 0.2, r['N'], f"{r['Z']:.3f}", fontsize=6.5, color='darkblue')
                    ax_c.set_title("Report 2: After-Cutting Spot Levels Plan")
                    ax_c.set_xlabel("Easting (m)")
                    ax_c.set_ylabel("Northing (m)")
                    ax_c.set_aspect('equal')
                    ax_c.grid(True, linestyle=':', alpha=0.5)

                    plt.tight_layout()
                    st.pyplot(fig_sp)

                with tab3:
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
                    ax1.plot(pts_ogl[:, 0], pts_ogl[:, 1], 'r^', markersize=4, label='OGL Points')
                    ax1.plot(pts_cut[:, 0], pts_cut[:, 1], 'bo', markersize=4, label='After-Cut Points')
                    bx, by = valid_poly.exterior.xy
                    ax1.plot(bx, by, 'g-', linewidth=2, label='Vertical Cut Outer Boundary')
                    ax1.set_title("5m × 5m Survey Points & Pit Outer Boundary")
                    ax1.set_xlabel("Easting (m)")
                    ax1.set_ylabel("Northing (m)")
                    ax1.set_aspect('equal')
                    ax1.grid(True, linestyle=':', alpha=0.6)
                    ax1.legend()

                    masked_d = np.ma.masked_where(~cut_mask, depth)
                    cf = ax2.pcolormesh(GX, GY, masked_d, cmap='YlOrRd', shading='auto')
                    plt.colorbar(cf, ax=ax2, label="Cut Depth (m)")
                    ax2.set_title(f"Excavation Depth Heatmap (Total Vol: {final_vol:.2f} m³)")
                    ax2.set_xlabel("Easting (m)")
                    ax2.set_ylabel("Northing (m)")
                    ax2.set_aspect('equal')
                    plt.tight_layout()
                    st.pyplot(fig)

                with tab4:
                    if sections_list:
                        sel_st = st.selectbox(f"Select {axis_lbl} Station (m)", [s['station'] for s in sections_list])
                        sec = next(s for s in sections_list if s['station'] == sel_st)
                        g_offs = get_grid_offsets(sec['dist'][-1], section_interval)
                        g_ogl = np.interp(g_offs, sec['dist'], sec['ogl'])
                        g_cut = np.interp(g_offs, sec['dist'], sec['cut'])

                        fig2, ax3 = plt.subplots(figsize=(10, 4.2))
                        ax3.spines['top'].set_visible(False)
                        ax3.spines['right'].set_visible(False)
                        ax3.plot([sec['dist'][0], sec['dist'][0]], [sec['ogl'][0], sec['cut'][0]], 'b-', linewidth=1.8)
                        ax3.plot([sec['dist'][-1], sec['dist'][-1]], [sec['ogl'][-1], sec['cut'][-1]], 'b-', linewidth=1.8)
                        ax3.plot(sec['dist'], sec['ogl'], 'r-', linewidth=1.5)
                        ax3.plot(g_offs, g_ogl, 'ro', markersize=5, label='OGL (Pre-Work)')
                        ax3.plot(sec['dist'], sec['cut'], 'b-', linewidth=1.5)
                        ax3.plot(g_offs, g_cut, 'bs', markersize=5, label='After-Cutting (Bed)')
                        ax3.fill_between(sec['dist'], sec['ogl'], sec['cut'], color='salmon', alpha=0.35, label=f"Cut Area: {sec['area']:.2f} m²")
                        ax3.set_title(f"{axis_lbl}: {sel_st:.2f} m | Vertical Cut Area: {sec['area']:.3f} m²")
                        ax3.set_xlabel("Distance Along Section (m)")
                        ax3.set_ylabel("Elevation / RL (m)")
                        ax3.grid(True, linestyle=':', alpha=0.6)
                        ax3.legend()
                        st.pyplot(fig2)

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("👈 बाईं ओर से एक OGL की फाइल और एक After-Cutting की फाइल (PNEZD) अपलोड करें, या ऊपर से **OGL Template / Cut Template** डाउनलोड करके फॉर्मेट देखें।")
    with st.expander("📋 Required CSV / TXT Format (PNEZD — बिना हेडर के 5 कॉलम)", expanded=True):
        st.markdown("""
        | Column 1 (`Pt`) | Column 2 (`Northing`) | Column 3 (`Easting`) | Column 4 (`RL / Z`) | Column 5 (`Code`) |
        | :--- | :--- | :--- | :--- | :--- |
        | `1` | `1000.000` | `2000.000` | `100.500` | `OGL` या `CUT` |
        """)
