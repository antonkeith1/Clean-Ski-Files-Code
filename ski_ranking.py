"""Rank four ski areas from best to worst for one date.

How it works:
1. Turn DATE into a month and a day of the week.
2. Get forecast snow from the internet.
3. Use past traffic and snow to predict how busy the highway will be.
4. Give each resort points, then print them from most to fewest.
"""

# import the packages; numpy is nicknamed np and pandas pd

import time
import numpy as np
import pandas as pd
import requests

DATE = "2026-12-04"  # the only user input: the day to check

# each traffic score point cancels 0.5 inch of snow in the ranking
TRAFFIC_WEIGHT = 0.5  
HEAVY_SNOW_IN = 4.0  # 4 inches or more counts as heavy snow
CM_PER_IN = 2.54  # centimeters in one inch
# inches of snow per mm of water, assuming a 10 to 1 snow-to-water ratio
IN_PER_MM = 0.4

# resort names and locations; Open-Meteo uses lat/lon to find snowfall
NAMES = ["Loveland", "Breckenridge", "Vail", "Winter Park"]
LATS = [39.6814, 39.4806, 39.6054, 39.8869]
LONS = [-105.9192, -106.0672, -106.3565, -105.7625]


# snow file column names and weekday names, in matching order
SNOW_COLUMNS = ["Loveland_snowfall_mm", "Breckenridge_snowfall_mm",
                "Vail_snowfall_mm", "Winter_Park_snowfall_mm"]
DAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday"]
# GitHub folder holding the data files, locked to one saved version
BASE_URL = ("https://raw.githubusercontent.com/antonkeith1/SKI-FINAL/"
            + "0348bdd10503b2450c32c744849b0793a604ce01/")


def date_info(date_text):
    """Return the month and weekday number (0 = Sunday) of a date.

    Works from 2026-11-01 to 2027-04-30. Other text returns None, None.
    """
    # beginning text, month number and length of each ski season month
    starts = ["2026-11-", "2026-12-", "2027-01-", "2027-02-", "2027-03-",
              "2027-04-"]
    months = [11, 12, 1, 2, 3, 4]
    lengths = [30, 31, 31, 28, 31, 30]
    count = 0
    # build every date in order until one matches the input
    for m in range(6):
        for day in range(1, lengths[m] + 1):
            day_text = str(day)
            if day < 10:
                day_text = "0" + day_text
            if starts[m] + day_text == date_text:
                # remainder after whole weeks (Nov 1, 2026 is a Sunday)
                weekday = count - 7 * (count // 7)
                return months[m], weekday
            count = count + 1
    return None, None


def get_snow(lat, lon, date_text):
    """Return two things: the forecast and an error message.

    forecast holds "before" (inches the day before), "on" (inches on the
    date) and "day" (1 = today, up to 16). If it fails, forecast is None.
    If it works, the error message is empty.
    """
    # web address asking for daily snowfall at this location
    url = ("https://api.open-meteo.com/v1/forecast?latitude=" + str(lat)
           + "&longitude=" + str(lon)
           + "&daily=snowfall_sum&timezone=America%2FDenver"
           + "&past_days=1&forecast_days=16")
    error = ""
    # try up to 3 times in case the internet request fails
    for attempt in range(3):
        try:
            reply = requests.get(url, timeout=30)
            daily = reply.json()["daily"]
            dates = daily["time"]
            snow_cm = daily["snowfall_sum"]
            # start at 1 so there is always a day before to look at
            for i in range(1, len(dates)):
                if dates[i] == date_text:
                    forecast = {"before": snow_cm[i - 1] / CM_PER_IN,
                                "on": snow_cm[i] / CM_PER_IN,
                                "day": i}
                    return forecast, ""
            return None, "date is outside the forecast window"
        except Exception as err:
            error = repr(err)
            time.sleep(3)
    return None, error


def load_data():
    """Read both files and report impossible values.

    Returns the traffic table, the snow table and row_of, which says
    what row of the snow table each date is on.
    """
    # read the traffic and snow files
    traffic = pd.read_csv(BASE_URL + "Traffic_2023-2025_combined.csv")
    snow = pd.read_csv(BASE_URL + "ski_snowfall_2023_2025%20CVS.csv")

    # add the 24 hourly counts and mark rows with blank or negative hours
    total = 0
    good = traffic["HOUR0"] >= 0
    for h in range(24):
        hour = traffic["HOUR" + str(h)]
        good = good & (hour >= 0)
        total = total + hour
    traffic["vehicles"] = total
    traffic["day"] = pd.to_datetime(traffic["FormattedDate"])
    if good.sum() < len(traffic):
        print(f"Dropped bad traffic rows: {len(traffic) - good.sum()}")
        print(traffic[good == False]["FormattedDate"].to_numpy())
        traffic = traffic[good]

    # report any blank or negative snow values
    for column in SNOW_COLUMNS:
        good = snow[column] >= 0
        if good.sum() < len(snow):
            print("Skipped bad snow values in " + column)
            print(snow[good == False]["date"].to_numpy())

    # lets us look up which snow file row belongs to a date
    snow_days = pd.to_datetime(snow["date"])
    row_of = {}
    for i in range(len(snow)):
        row_of[snow_days[i]] = i
    return {"traffic": traffic, "snow": snow, "row_of": row_of}


def get_past_days(data, name, column):
    """Return lists describing one resort's past November-April days."""
    traffic = data["traffic"]
    # keep one resort, then group its two highway directions by date
    one = traffic[traffic["RESORT"] == name]
    daily = one.groupby(["COUNTDATE", "day"])["vehicles"].agg(
        ["mean", "count"])
    totals = (daily["mean"] * daily["count"]).to_numpy()
    counts = daily["count"].to_numpy()
    snow_in = data["snow"][column].to_numpy() * IN_PER_MM

    months, weekdays, vehicles, snows = [], [], [], []
    # keep only winter days that have both directions
    for k in range(len(totals)):
        number, day = daily.index[k]
        month = (number // 100) - 100 * (number // 10000)
        row = data["row_of"][day]
        winter = month >= 11 or month <= 4
        if winter and counts[k] == 2 and row + 1 < len(snow_in):
            # use the next row because the snow file appears one day late
            if snow_in[row + 1] >= 0:
                months.append(month)
                weekdays.append(row - 7 * (row // 7))
                vehicles.append(totals[k])
                snows.append(snow_in[row + 1])
    return {"month": months, "weekday": weekdays,
            "vehicles": vehicles, "snow": snows}


def traffic_score(days, month, weekday, forecast_snow):
    """Predict traffic from get_past_days() output.

    month: 11, 12 or 1-4. weekday: 0 = Sunday. forecast_snow: inches.
    Traffic means highway vehicles, not skiers.
    """
    table = pd.DataFrame(days)
    # normal traffic for each month and weekday combination
    normals = table.groupby(["month", "weekday"])["vehicles"].mean()

    # 1.0 means a normal day, above 1.0 means busier than normal
    compared = []
    for k in range(len(days["vehicles"])):
        normal = normals.loc[days["month"][k], days["weekday"][k]]
        compared.append(days["vehicles"][k] / normal)

    past_snow = np.array(days["snow"])
    # fit a straight line: how traffic changes with snowfall
    slope, intercept = np.polyfit(past_snow, np.array(compared), 1)

    # do not predict beyond the largest snowfall seen in the past
    snow = np.clip(forecast_snow, 0, past_snow.max())
    predicted = normals.loc[month, weekday] * (slope * snow + intercept)
    busiest = table["vehicles"].max()
    # scale to 0-10 compared with the busiest past day
    return np.clip(10 * predicted / busiest, 0, 10)


def main():
    """Run the whole program for DATE."""
    # stop early if the date is not valid
    month, weekday = date_info(DATE)
    if month == None:
        print("DATE must be YYYY-MM-DD, 2026-11-01 to 2027-04-30")
        return

    data = load_data()
    names, totals, scores, points, warnings = [], [], [], [], []
    # get the forecast and traffic score for each resort
    for r in range(len(NAMES)):
        forecast, error = get_snow(LATS[r], LONS[r], DATE)
        time.sleep(1)
        if error == "":
            days = get_past_days(data, NAMES[r], SNOW_COLUMNS[r])
            score = traffic_score(days, month, weekday, forecast["on"])
            total = forecast["before"] + forecast["on"]
            names.append(NAMES[r])
            totals.append(total)
            scores.append(score)
            # more snow raises points, more traffic lowers them
            points.append(total - TRAFFIC_WEIGHT * score)
            day_number = forecast["day"]
            if forecast["on"] >= HEAVY_SNOW_IN:
                warnings.append("HEAVY SNOW at " + NAMES[r]
                                + ": roads may be bad. use caution.")
        else:
            warnings.append("LIVE DATA NOT AVAILABLE for " + NAMES[r]
                            + ":\n  " + error)

    print("SKI DAY RANKING: " + DAY_NAMES[weekday] + " " + DATE)
    if len(names) >= 2:
        # forecasts closer to today get a higher confidence label
        level = "low"
        if day_number <= 3:
            level = "high"
        elif day_number <= 7:
            level = "moderate"
        print(f"LIVE FORECAST | Confidence: {level} (day {day_number} of 16)")
        print("-------------------------------------------------------")
        print("Rank Resort         2-day snow (in)   Traffic (0-10)")
        # sort from most points to fewest (minus sign reverses the order)
        order = np.argsort(-np.array(points))
        for place in range(len(order)):
            k = order[place]
            snow_text = f"{totals[k]:.2f}"
            print(f"{place + 1:<5}{names[k]:<15}{snow_text:<18}"
                  + f"{scores[k]:.0f}")
        print("-------------------------------------------------------")
    else:
        print("NO RANKING: live data is needed for at least two resorts.")
    # print any heavy snow or missing data warnings
    for text in warnings:
        print(text)
    print("Weather data by Open-Meteo.com")


main()
