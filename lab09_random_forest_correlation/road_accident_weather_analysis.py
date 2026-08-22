import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# =====================================================
#  LOAD AND CLEAN DATA
# =====================================================
weather_df = pd.read_csv("data/Acc_Classified_according_to_Type_of_Weather_Condition_2014_and_2016.csv")
weather_df = weather_df.rename(columns={'State/ UT': 'States/UTs'})

# Remove any total rows
weather_df = weather_df[weather_df['States/UTs'] != 'Total']

# =====================================================
#  ZONES MAPPING
# =====================================================
north_india = ['Jammu & Kashmir', 'Punjab', 'Himachal Pradesh', 'Haryana', 'Uttarakhand', 'Uttar Pradesh', 'Chandigarh', 'Jammu and Kashmir', 'Delhi']
east_india = ['Bihar', 'Odisha', 'Jharkhand', 'West Bengal', 'Orissa']
south_india = ['Andhra Pradesh', 'Karnataka', 'Kerala', 'Tamil Nadu', 'Telangana']
west_india = ['Rajasthan', 'Gujarat', 'Goa', 'Maharashtra', 'Goa']
central_india = ['Madhya Pradesh', 'Chhattisgarh']
north_east_india = ['Assam', 'Sikkim', 'Nagaland', 'Meghalaya', 'Manipur', 'Mizoram', 'Tripura', 'Arunachal Pradesh']
ut_india = ['Andaman and Nicobar Islands', 'Dadra and Nagar Haveli', 'Puducherry', 'Andaman & Nicobar Islands', 'Dadra & Nagar Haveli', 'Daman & Diu', 'Lakshadweep', 'A & N Islands', 'D & N Haveli']

def get_zonal_names(row):
    state = row['States/UTs'].strip()
    if state in north_india:
        return 'North Zone'
    if state in south_india:
        return 'South Zone'
    if state in east_india:
        return 'East Zone'
    if state in west_india:
        return 'West Zone'
    if state in central_india:
        return 'Central Zone'
    if state in north_east_india:
        return 'NE Zone'
    if state in ut_india:
        return 'Union Terr'
    return 'No Value'

weather_df['Zones'] = weather_df.apply(get_zonal_names, axis=1)

# =====================================================
#  SPLIT KILLED / INJURED COLUMNS
# =====================================================
total_col = [col for col in weather_df.columns if 'Total' in col]
killed_col = [col for col in weather_df.columns if 'Killed' in col]
injured_col = [col for col in weather_df.columns if 'Injured' in col]

weather_df_killed = weather_df.drop(columns=total_col + injured_col)
weather_df_injured = weather_df.drop(columns=total_col + killed_col)

# =====================================================
#  HELPER FUNCTION TO CLEAN PIVOT
# =====================================================
def safe_pivot(sub_df, index_col):
    numeric_cols = sub_df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    df = pd.pivot_table(
        sub_df,
        index=[index_col],
        values=numeric_cols,
        aggfunc='sum'
    ).reset_index()

    df['Total'] = df[numeric_cols].sum(axis=1)
    df['Total'] = pd.to_numeric(df['Total'], errors='coerce').fillna(0)

    return df


# =====================================================
#  SOUTH ZONE KILLED – WEATHER CONDITIONS
# =====================================================
sub_df = weather_df_killed[weather_df_killed['Zones'] == 'South Zone']
df = safe_pivot(sub_df, 'Zones')

df_weather = df.T.reset_index()
df_weather.columns = ['Weather Conditions', 'Total']
df_weather = df_weather.drop(index=0)
df_weather = df_weather.sort_values(by='Total', ascending=False).head(10)

plt.figure(figsize=(20, 10))
sns.barplot(x=df_weather['Weather Conditions'], y=df_weather['Total'])
plt.ylabel('# of People Killed')
plt.xlabel('Weather Conditions')
plt.title('Southern Zone – People Killed by Weather Condition')
plt.xticks(rotation=90)
plt.show()


# =====================================================
#  SOUTH ZONE KILLED – STATEWISE LINEPLOT
# =====================================================
sub_df = weather_df_killed[weather_df_killed['Zones'] == 'South Zone']
df_state = safe_pivot(sub_df, 'States/UTs')

cols = df_state.columns[2:13]
df_state = df_state.sort_values(by='Total', ascending=False).head(5)

plt.figure(figsize=(20, 10))
for col in cols:
    sns.lineplot(x=df_state['States/UTs'], y=df_state[col], label=col)

plt.ylabel('# of People Killed')
plt.title('Southern Zone – Statewise Deaths by Weather Condition')
plt.legend(loc='upper left')
plt.show()


# =====================================================
#  SOUTH ZONE INJURED — WEATHER CONDITIONS
# =====================================================
sub_df = weather_df_injured[weather_df_injured['Zones'] == 'South Zone']
df = safe_pivot(sub_df, 'Zones')

df_weather = df.T.reset_index()
df_weather.columns = ['Weather Conditions', 'Total']
df_weather = df_weather.drop(index=0)
df_weather = df_weather.sort_values(by='Total', ascending=False).head(10)

plt.figure(figsize=(20, 10))
sns.barplot(x=df_weather['Weather Conditions'], y=df_weather['Total'])
plt.ylabel('# of People Injured')
plt.xlabel('Weather Conditions')
plt.title('Southern Zone – People Injured by Weather Condition')
plt.xticks(rotation=90)
plt.show()


# =====================================================
#  SOUTH ZONE INJURED – STATEWISE LINEPLOT
# =====================================================
sub_df = weather_df_injured[weather_df_injured['Zones'] == 'South Zone']
df_state = safe_pivot(sub_df, 'States/UTs')

cols = df_state.columns[2:13]
df_state = df_state.sort_values(by='Total', ascending=False).head(5)

plt.figure(figsize=(20, 10))
for col in cols:
    sns.lineplot(x=df_state['States/UTs'], y=df_state[col], label=col)

plt.ylabel('# of People Injured')
plt.title('Southern Zone – Statewise Injuries by Weather Condition')
plt.legend(loc='upper left')
plt.show()


# =====================================================
#  NORTH ZONE KILLED – WEATHER CONDITIONS
# =====================================================
sub_df = weather_df_killed[weather_df_killed['Zones'] == 'North Zone']
df = safe_pivot(sub_df, 'Zones')

df_weather = df.T.reset_index()
df_weather.columns = ['Weather Conditions', 'Total']
df_weather = df_weather.drop(index=0)
df_weather = df_weather.sort_values(by='Total', ascending=False).head(10)

plt.figure(figsize=(20, 10))
sns.barplot(x=df_weather['Weather Conditions'], y=df_weather['Total'])
plt.ylabel('# of People Killed')
plt.xlabel('Weather Conditions')
plt.title('Northern Zone – People Killed by Weather Condition')
plt.xticks(rotation=90)
plt.show()


# =====================================================
#  NORTH ZONE KILLED – STATEWISE LINEPLOT
# =====================================================
sub_df = weather_df_killed[weather_df_killed['Zones'] == 'North Zone']
df_state = safe_pivot(sub_df, 'States/UTs')

cols = df_state.columns[2:15]
df_state = df_state.sort_values(by='Total', ascending=False).head(7)

plt.figure(figsize=(20, 10))
for col in cols:
    sns.lineplot(x=df_state['States/UTs'], y=df_state[col], label=col)

plt.ylabel('# of People Killed')
plt.title('Northern Zone – Statewise Deaths by Weather Condition')
plt.legend(loc='upper left')
plt.show()


# =====================================================
#  NORTH ZONE INJURED – WEATHER CONDITIONS
# =====================================================
sub_df = weather_df_injured[weather_df_injured['Zones'] == 'North Zone']
df = safe_pivot(sub_df, 'Zones')

df_weather = df.T.reset_index()
df_weather.columns = ['Weather Conditions', 'Total']
df_weather = df_weather.drop(index=0)
df_weather = df_weather.sort_values(by='Total', ascending=False).head(10)

plt.figure(figsize=(20, 10))
sns.barplot(x=df_weather['Weather Conditions'], y=df_weather['Total'])
plt.ylabel('# of People Injured')
plt.xlabel('Weather Conditions')
plt.title('Northern Zone – People Injured by Weather Condition')
plt.xticks(rotation=90)
plt.show()


# =====================================================
#  NORTH ZONE INJURED – STATEWISE LINEPLOT
# =====================================================
sub_df = weather_df_injured[weather_df_injured['Zones'] == 'North Zone']
df_state = safe_pivot(sub_df, 'States/UTs')

cols = df_state.columns[2:15]
df_state = df_state.sort_values(by='Total', ascending=False).head(7)

plt.figure(figsize=(20, 10))
for col in cols:
    sns.lineplot(x=df_state['States/UTs'], y=df_state[col], label=col)

plt.ylabel('# of People Injured')
plt.title('Northern Zone – Statewise Injuries by Weather Condition')
plt.legend(loc='upper left')
plt.show()
