#ZIPPTO NIGHT OWL DASHBOARD
#RUN WITH: streamlit run app.py

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl", page_icon="🌙", layout="wide")

#COLORS: VIOLET = NIGHT, AMBER = DAY, TEAL = FREE DELIVERY, GREY = CONTROL
NIGHT, DAY, FREE, CONTROL = "#8b7cf6", "#c98500", "#199e70", "#8d90a8"
CARD, GRID, TEXT, MUTED = "#171a2e", "#2b2f4a", "#eceafb", "#a9abc4"

LAUNCH = pd.Timestamp("2026-09-28")
FIRST_DAY = pd.Timestamp("2026-08-03")
CITIES = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
BANDS = ["Night 0-4", "Morning 4-12", "Afternoon 12-17", "Evening 17-22", "Late evening 22-24"]
GROUPS = {"Everyone": None, "Free delivery": "free_delivery", "Control": "control"}

st.markdown(f"""
<style>
.block-container {{padding-top: 2.6rem; max-width: 1280px;}}
.hero {{background: linear-gradient(110deg, #2a2360 0%, #171a2e 70%); border: 1px solid {GRID};
        border-radius: 16px; padding: 1.2rem 1.6rem; margin-bottom: .6rem;}}
.hero h1 {{font-size: 1.8rem; margin: 0; padding: 0; color: {TEXT};}}
.hero p {{margin: .35rem 0 0 0; color: #c9c8e2; font-size: 1rem;}}
[data-testid="stMetric"] {{background: {CARD};}}
[data-testid="stMetricValue"] {{font-size: 1.65rem;}}
</style>
""", unsafe_allow_html=True)


# ---------- DATA ----------

@st.cache_data
def load_data():
    orders = pd.read_parquet("data_clean/orders_clean.parquet", columns=[
        "customer_id", "store_id", "city", "created_ist", "gmv", "discount", "delivery_fee", "refund_amt",
        "promised_minutes", "delivered_minutes", "hour", "is_night", "since_launch"])
    stores = pd.read_csv("data/stores.csv")
    rider_cost = pd.read_csv("data/cost_rider_by_hour.csv")
    users = pd.read_csv("data/experiment_assignment.csv")[["customer_id", "experiment_group"]].merge(
        pd.read_csv("data/customers.csv")[["customer_id", "city"]], on="customer_id", validate="one_to_one")
    with open("data/cost_sheet.json") as f:
        costs = json.load(f)

    orders = orders.merge(users[["customer_id", "experiment_group"]], on="customer_id", how="left", validate="many_to_one")
    orders = orders.merge(rider_cost, on="hour", how="left", validate="many_to_one")

    #MARGIN, THE SAME WAY AS IN THE ANALYSIS NOTEBOOK
    orders["margin_before_store"] = (
        costs["gross_margin_on_goods"] * (orders["gmv"] - orders["discount"]) + orders["delivery_fee"]
        - orders["rider_cost_per_order"] - costs["packaging_cost_per_order"])

    #EACH STORE'S NIGHT COST IS SHARED BY ALL ORDERS OF THAT STORE ON THAT NIGHT
    orders["date"] = orders["created_ist"].dt.normalize()
    orders["night_count"] = orders.groupby(["store_id", "date"])["is_night"].transform("sum")
    orders["store_cost"] = 0.0
    orders.loc[orders["is_night"], "store_cost"] = (
        costs["night_store_cost_per_store_per_night_inr"] / orders["night_count"])
    orders["margin"] = orders["margin_before_store"] - orders["store_cost"]

    orders["on_time"] = orders["delivered_minutes"] <= orders["promised_minutes"]
    orders["week"] = (orders["date"] - FIRST_DAY).dt.days // 7 + 1
    orders["band"] = pd.cut(orders["hour"], [0, 4, 12, 17, 22, 24], right=False, labels=BANDS).astype(str)
    orders["period"] = np.where(orders["is_night"], "Night", "Day")
    return orders, stores, users, costs


@st.cache_data
def experiment_result(cities, first_week, last_week):
    #NIGHT ORDERS PER ASSIGNED USER, INCLUDING USERS WITH NO NIGHT ORDERS
    orders, _, users, _ = load_data()
    people = users[users["city"].isin(cities)].set_index("customer_id")
    night = orders[orders["is_night"] & orders["city"].isin(cities) & orders["week"].between(first_week, last_week)]

    counts = night.groupby(["customer_id", "week"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=people.index, columns=range(first_week, last_week + 1), fill_value=0)
    margin = night.groupby("customer_id")["margin_before_store"].sum().reindex(people.index, fill_value=0)
    is_free = people["experiment_group"] == "free_delivery"

    def compare(values):
        f, c = values[is_free], values[~is_free]
        lift = f.mean() / c.mean() - 1
        error = np.sqrt((f.sem() / c.mean())**2 + (f.mean() * c.sem() / c.mean()**2)**2)
        return {"free": f.mean(), "control": c.mean(), "lift": 100 * lift,
                "low": 100 * (lift - 1.96 * error), "high": 100 * (lift + 1.96 * error)}

    total = counts.sum(axis=1)
    weekly = pd.DataFrame([{"week": w, **compare(counts[w])} for w in counts.columns])
    return compare(total), compare((total > 0).astype(int)), compare(margin), weekly, int(is_free.sum()), int((~is_free).sum())


orders, stores, users, costs = load_data()
night_store_cost = costs["night_store_cost_per_store_per_night_inr"]


# ---------- HELPERS ----------

def rupees(value, decimals=0):
    return f"{'−' if value < 0 else ''}₹{abs(value):,.{decimals}f}"

def big_rupees(value):
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:.2f} Cr"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:.2f} L"
    return rupees(value)

def summary(data):
    per_customer = data.groupby("customer_id").size()
    return {"orders": len(data), "gmv": data["gmv"].sum(), "aov": data["gmv"].mean(), "margin": data["margin"].mean(),
            "repeat": 100 * (per_customer >= 2).mean(), "on_time": 100 * data["on_time"].mean()}

def style(figure, height=340, y_title=None, legend=True):
    figure.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=13), margin=dict(l=10, r=10, t=34 if legend else 12, b=10),
        showlegend=legend, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=TEXT)),
        hoverlabel=dict(bgcolor="#23274a", bordercolor=GRID, font=dict(color=TEXT)),
        bargap=0.35, bargroupgap=0.06, barcornerradius=4)
    figure.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False, automargin=True, title_standoff=12)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=MUTED, title=y_title, automargin=True)
    return figure

def show(figure, key, **options):
    return st.plotly_chart(figure, key=key, width="stretch", theme=None, config={"displayModeBar": False}, **options)


# ---------- HEADER AND FILTERS ----------

st.markdown("""<div class="hero"><h1>🌙 Zippto Night Owl</h1>
<p>Does delivering from midnight to 4 AM make money, and does free delivery build a habit?</p></div>""",
            unsafe_allow_html=True)

DEFAULTS = {"f_city": CITIES, "f_band": BANDS, "f_group": "Everyone",
            "drill_city": "All cities", "drill_store": "All stores"}
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)
st.session_state.setdefault("reset_count", 0)

def reset_filters():
    for name, value in DEFAULTS.items():
        st.session_state[name] = value
    st.session_state["reset_count"] += 1   #A NEW KEY PUTS THE WEEK SLIDER BACK TO ITS DEFAULT

def week_label(week):
    return f"W{week} ({(FIRST_DAY + pd.Timedelta(weeks=week - 1)).strftime('%d %b')})"

with st.container(border=True):
    left, right = st.columns([4, 6], gap="medium")
    picked_cities = left.pills("City", CITIES, selection_mode="multi", key="f_city")
    picked_bands = right.pills("Hour band", BANDS, selection_mode="multi", key="f_band")
    first_week, last_week = left.select_slider("Week (night delivery launched in W9)", options=list(range(1, 17)),
                                               value=(9, 16), format_func=week_label,
                                               key=f"f_weeks_{st.session_state['reset_count']}")
    with right:
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        picked_group = a.segmented_control("Experiment group", list(GROUPS), key="f_group") or "Everyone"
        b.button("Reset", on_click=reset_filters, icon=":material/restart_alt:", width="stretch")

#NOTHING PICKED MEANS EVERYTHING
picked_cities = picked_cities or CITIES
picked_bands = picked_bands or BANDS

data = orders[orders["city"].isin(picked_cities) & orders["band"].isin(picked_bands) & orders["week"].between(first_week, last_week)]
if GROUPS[picked_group]:
    data = data[data["experiment_group"] == GROUPS[picked_group]]

if data.empty:
    st.info("No orders match these filters. Night delivery only exists from week 9, so try later weeks or another hour band.")
    st.stop()


# ---------- THE SIX NUMBERS ----------

now = summary(data)
cards = st.columns(6)
cards[0].metric("Orders", f"{now['orders']:,}", border=True, help="Delivered orders after cleaning")
cards[1].metric("GMV", big_rupees(now["gmv"]), border=True, help="Total price of goods, before discounts and refunds")
cards[2].metric("Average order value", rupees(now["aov"]), border=True, help="GMV divided by orders")
cards[3].metric("Margin per order", rupees(now["margin"], 1), border=True,
                help="22% of (GMV − discount) + delivery fee − rider − packaging − night store cost. Refunds are not included.")
cards[4].metric("Repeat rate", f"{now['repeat']:.1f}%", border=True,
                help="Of the customers with an order in this selection, the share with 2 or more")
cards[5].metric("On-time", f"{now['on_time']:.1f}%", border=True,
                help="Delivered within the promised time: 15 minutes at night, 10 minutes by day")

overview, drill, experiment, what_if = st.tabs(
    ["📊 Overview", "🔎 City, store, hour", "🧪 Free delivery test", "🎛️ Break-even calculator"])


# ---------- TAB 1: OVERVIEW ----------

with overview:
    left, right = st.columns(2, gap="large")
    weekly = data.groupby(["week", "period"]).agg(
        orders=("gmv", "size"), gmv=("gmv", "sum"), aov=("gmv", "mean"),
        margin=("margin", "mean"), on_time=("on_time", "mean")).reset_index()
    weekly["on_time"] *= 100

    with left:
        choices = {"Orders": "orders", "GMV": "gmv"}
        measure = st.segmented_control("Weekly total", list(choices), default="Orders", key="weekly_total") or "Orders"
        figure = go.Figure()
        for period, color in [("Day", DAY), ("Night", NIGHT)]:
            rows = weekly[weekly["period"] == period]
            number = "₹%{y:,.0f}" if measure == "GMV" else "%{y:,}"
            figure.add_bar(x=rows["week"], y=rows[choices[measure]], name=period, marker=dict(color=color, line=dict(color="#0f1120", width=1)),
                           hovertemplate=f"{period}: {number}<extra></extra>")
        figure.update_layout(barmode="stack", hovermode="x unified")
        figure.update_xaxes(title="Week", dtick=1)
        show(style(figure), "weekly_bars")

    with right:
        choices = {"Margin per order": "margin", "Average order value": "aov", "On-time %": "on_time"}
        measure = st.segmented_control("Weekly average", list(choices), default="Margin per order", key="weekly_average") or "Margin per order"
        figure = go.Figure()
        for period, color in [("Day", DAY), ("Night", NIGHT)]:
            rows = weekly[weekly["period"] == period]
            number = "%{y:.1f}%" if measure == "On-time %" else "₹%{y:,.1f}"
            figure.add_scatter(x=rows["week"], y=rows[choices[measure]], name=period, mode="lines+markers",
                               line=dict(color=color, width=2), marker=dict(size=8), hovertemplate=f"{period}: {number}<extra></extra>")
        figure.update_layout(hovermode="x unified")
        figure.update_xaxes(title="Week", dtick=1)
        figure.update_yaxes(rangemode="tozero")
        show(style(figure), "weekly_lines")

    st.markdown("##### Margin per order by city and time of day")
    table = data.pivot_table(index="city", columns="band", values="margin", aggfunc="mean")
    table = table.reindex(index=[c for c in CITIES if c in table.index], columns=[b for b in BANDS if b in table.columns])
    figure = go.Figure(go.Heatmap(
        z=table.values, x=table.columns, y=table.index, zmin=-100, zmax=100, xgap=3, ygap=3,
        colorscale=[[0, "#c43d3f"], [0.5, "#383b52"], [1, "#2370cd"]], showscale=False,
        text=[["" if pd.isna(v) else rupees(v, 1) for v in row] for row in table.values], texttemplate="%{text}",
        textfont=dict(color="#ffffff", size=14), hovertemplate="%{y}, %{x}<br>%{text} per order<extra></extra>"))
    figure.update_yaxes(autorange="reversed")
    show(style(figure, height=90 + 48 * len(table), legend=False), "heatmap")
    st.caption("Blue cells make money on each order, red cells lose money, and grey cells are close to zero.")

    with st.expander("Night against day, as a table"):
        rows = {name: summary(part) for name, part in data.groupby("period")}
        st.dataframe(pd.DataFrame(rows).T.rename(columns={
            "orders": "Orders", "gmv": "GMV (₹)", "aov": "Average order value (₹)", "margin": "Margin per order (₹)",
            "repeat": "Repeat rate (%)", "on_time": "On-time (%)"}).style.format("{:,.2f}").format("{:,.0f}", subset=["Orders", "GMV (₹)"]))


# ---------- TAB 2: DRILL-DOWN ----------

def clicked(chart_key, level):
    points = st.session_state[chart_key]["selection"]["points"]
    if points:
        st.session_state["drill_" + level] = points[0]["x"]
        if level == "city":
            st.session_state["drill_store"] = "All stores"

def city_changed():
    st.session_state["drill_store"] = "All stores"

with drill:
    city_options = ["All cities"] + [c for c in CITIES if c in picked_cities]
    if st.session_state["drill_city"] not in city_options:
        st.session_state["drill_city"] = "All cities"
        st.session_state["drill_store"] = "All stores"

    a, b, c = st.columns([1, 1, 2], vertical_alignment="bottom")
    city = a.selectbox("City", city_options, key="drill_city", on_change=city_changed)
    store_options = ["All stores"] + (sorted(stores.loc[stores["city"] == city, "store_id"]) if city != "All cities" else [])
    if st.session_state["drill_store"] not in store_options:
        st.session_state["drill_store"] = "All stores"
    store = b.selectbox("Store", store_options, key="drill_store", disabled=city == "All cities")
    measures = {"Margin per order": "margin", "Orders": "orders", "GMV": "gmv", "On-time %": "on_time"}
    measure = c.segmented_control("Show", list(measures), default="Margin per order", key="drill_measure") or "Margin per order"

    if city == "All cities":
        level, part, hint = "city", data, "Click a bar to open that city's stores."
    elif store == "All stores":
        level, part, hint = "store_id", data[data["city"] == city], "Click a bar to open that store's hours. Stores without a violet bar are closed at night."
    else:
        level, part, hint = "hour", data[data["store_id"] == store], "To go back up, set Store or City to All."

    st.markdown(f"##### {measure} by {level.replace('store_id', 'store')}"
                + ("" if city == "All cities" else f" · {city}") + ("" if store == "All stores" else f" · {store}"))
    st.caption(hint)

    if part.empty:
        st.info("No orders here for the current filters.")
    else:
        rows = part.groupby([level, "period"]).agg(orders=("gmv", "size"), gmv=("gmv", "sum"),
                                                   margin=("margin", "mean"), on_time=("on_time", "mean")).reset_index()
        rows["on_time"] *= 100
        column = measures[measure]
        order = [x for x in CITIES if x in set(rows["city"])] if level == "city" else sorted(rows[level].unique())
        figure = go.Figure()
        for period, color in [("Day", DAY), ("Night", NIGHT)]:
            values = rows[rows["period"] == period]
            number = {"margin": "₹%{y:,.1f}", "gmv": "₹%{y:,.0f}", "orders": "%{y:,}", "on_time": "%{y:.1f}%"}[column]
            figure.add_bar(x=values[level], y=values[column], name=period, marker_color=color,
                           hovertemplate=f"%{{x}}, {period}: {number}<extra></extra>",
                           text=[] if level == "hour" else [
                               {"margin": rupees(v), "gmv": big_rupees(v), "orders": f"{v:,.0f}", "on_time": f"{v:.0f}%"}[column] for v in values[column]],
                           textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
                           selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
        if level == "hour":
            figure.update_layout(barmode="overlay")
            figure.update_xaxes(title="Hour of the day (Indian time)", dtick=1)
        else:
            figure.update_xaxes(categoryorder="array", categoryarray=order)
        style(figure, height=380)
        if level == "hour":
            show(figure, "chart_hour")
        else:
            key = f"chart_{level}_{city}"
            show(figure, key, on_select=lambda: clicked(key, "city" if level == "city" else "store"), selection_mode="points")
        with st.expander("See these numbers as a table"):
            st.dataframe(rows.rename(columns={level: level.replace("store_id", "store").capitalize(), "period": "Period", "orders": "Orders", "gmv": "GMV (₹)",
                                              "margin": "Margin per order (₹)", "on_time": "On-time (%)"}).round(2), hide_index=True)


# ---------- TAB 3: EXPERIMENT ----------

with experiment:
    if last_week < 9:
        st.info("The free delivery test started in week 9. Move the week filter to week 9 or later.")
    else:
        start = max(first_week, 9)
        orders_result, conversion, margin_result, weekly_lift, free_users, control_users = experiment_result(
            tuple(picked_cities), start, last_week)
        st.caption(f"Night orders per assigned user, weeks {start} to {last_week}: {free_users:,} free delivery and {control_users:,} control users. "
                   "This tab follows the city and week filters only, because it always compares both groups at night.")

        a, b, c = st.columns(3)
        a.metric("Lift in night orders", f"{round(orders_result['lift'], 1) + 0:+.1f}%", border=True,
                 help=f"Free delivery {orders_result['free']:.3f} against control {orders_result['control']:.3f} orders per user")
        a.caption(f"Likely range {orders_result['low']:+.1f}% to {orders_result['high']:+.1f}%")
        b.metric("Users who ordered at night", f"{100 * conversion['free']:.1f}% vs {100 * conversion['control']:.1f}%", border=True,
                 help="Free delivery against control")
        b.caption(f"Lift {conversion['lift']:+.1f}%, likely range {conversion['low']:+.1f}% to {conversion['high']:+.1f}%")
        c.metric("Night margin per user", f"{rupees(margin_result['free'], 1)} vs {rupees(margin_result['control'], 1)}", border=True,
                 help="Before store cost, because the stores are open for both groups anyway")
        c.caption(f"Free delivery changes margin by {rupees(margin_result['free'] - margin_result['control'], 1)} per user")

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("##### Weekly lift from free delivery")
            figure = go.Figure(go.Scatter(
                x=weekly_lift["week"], y=weekly_lift["lift"], mode="lines+markers", line=dict(color=FREE, width=2), marker=dict(size=9),
                error_y=dict(type="data", symmetric=False, array=weekly_lift["high"] - weekly_lift["lift"],
                             arrayminus=weekly_lift["lift"] - weekly_lift["low"], color=FREE, thickness=1.2, width=5),
                customdata=weekly_lift[["low", "high"]],
                hovertemplate="Week %{x}: %{y:+.1f}%<br>Likely range %{customdata[0]:+.1f}% to %{customdata[1]:+.1f}%<extra></extra>"))
            figure.update_xaxes(title="Week", dtick=1)
            figure.update_yaxes(ticksuffix="%")
            show(style(figure, legend=False), "lift")
            st.caption("Bars show the 95% range. If a bar crosses 0, that week may have no real effect.")
        with right:
            st.markdown("##### Night orders per user, each week")
            figure = go.Figure()
            for name, column, color in [("Free delivery", "free", FREE), ("Control", "control", CONTROL)]:
                figure.add_scatter(x=weekly_lift["week"], y=weekly_lift[column], name=name, mode="lines+markers",
                                   line=dict(color=color, width=2), marker=dict(size=8), hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>")
            figure.update_layout(hovermode="x unified")
            figure.update_xaxes(title="Week", dtick=1)
            figure.update_yaxes(rangemode="tozero")
            show(style(figure), "per_user")


# ---------- TAB 4: BREAK-EVEN ----------

with what_if:
    night = orders[orders["is_night"] & orders["city"].isin(picked_cities)]
    paying = night[night["experiment_group"] == "control"]
    nights = night["date"].nunique()
    open_stores = int((stores["night_enabled"] & stores["city"].isin(picked_cities)).sum())
    actual = len(night) / (open_stores * nights)

    st.caption("Uses all night orders since launch for the picked cities. Move the controls to see when a night store pays for itself.")
    left, right = st.columns([1, 2], gap="large")
    with left:
        volume = st.slider("Orders per store per night", 10.0, 80.0, round(actual, 1), step=0.1, format="%.1f",
                           key="w_volume_" + "_".join(sorted(picked_cities)))
        fee = st.radio("Night delivery fee", ["As today (half the users free)", "Everyone pays ₹25"], key="w_fee")
        store_cost = st.slider("Night store cost (₹ per store per night)", 1000, 4000, int(night_store_cost), step=100, key="w_cost")
    before_store = (paying if fee.startswith("Everyone") else night)["margin_before_store"].mean()
    result = before_store - store_cost / volume
    needed = store_cost / before_store

    with right:
        a, b, c = st.columns(3)
        a.metric("Margin per night order", rupees(result, 1), border=True)
        b.metric("Orders needed to break even", f"{needed:.0f}", border=True, help="Per store, per night")
        c.metric("Orders today", f"{actual:.1f}", border=True, help="Average per store, per night, since launch")
        c.caption(f"Actual margin: {rupees(night['margin'].mean(), 1)} per order")
        x = np.arange(10, 81)
        figure = go.Figure(go.Scatter(x=x, y=before_store - store_cost / x, mode="lines", line=dict(color=NIGHT, width=2),
                                      hovertemplate="%{x} orders: ₹%{y:.1f} per order<extra></extra>"))
        figure.add_scatter(x=[volume], y=[result], mode="markers", marker=dict(size=13, color=TEXT, line=dict(color=NIGHT, width=3)), hoverinfo="skip")
        if needed <= 80:
            figure.add_vline(x=needed, line=dict(color=MUTED, width=1, dash="dot"), annotation_text="Break-even", annotation_font_color=TEXT)
        figure.update_xaxes(title="Orders per store per night")
        figure.update_yaxes(tickprefix="₹")
        show(style(figure, legend=False), "break_even")
    st.caption("This is an estimate. If everyone pays, some customers may order less, so the number of orders could fall too.")
