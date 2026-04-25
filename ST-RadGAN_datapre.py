import xarray as xr
import numpy as np
import os
import glob
import pandas as pd

# --- 配置参数 ---
GRIB_DIR_PATH = r'/ai/remote/GAT/data/grib'
NC4_DIR_PATH = r'/ai/remote/GAT/data/nc4'
OUTPUT_DIR = './data/processed'
FINE_OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'fine_processed_hourly.nc')
COARSE_OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'coarse_regridded_hourly.nc')
LAT_RANGE = (3.97, 53.55)   
LON_RANGE = (73.67, 135.08) 

def prepare_yearly_hourly_data(grib_dir, nc4_dir, lat_range, lon_range):
    print("--- 开始处理全年小时级数据 ---")
    print("加载 GRIB 和 NC4 文件...")
    grib_files = sorted(glob.glob(os.path.join(grib_dir, '*.grib')))
    ds_fine = xr.open_mfdataset(grib_files, engine='cfgrib', combine='by_coords', chunks={'time': 48},
                                backend_kwargs={'filter_by_keys': {'typeOfLevel': 'surface'}})
    nc4_files = sorted(glob.glob(os.path.join(nc4_dir, 'MERRA2*.SUB.nc')))
    ds_coarse = xr.open_mfdataset(nc4_files, combine='by_coords', chunks={'time': 48})
    print("统一坐标系...")
    if 'longitude' in ds_fine.coords: ds_fine = ds_fine.rename({'longitude': 'lon', 'latitude': 'lat'})
    if ds_fine['lon'].max() > 180: ds_fine.coords['lon'] = (ds_fine['lon'] + 180) % 360 - 180
    if ds_coarse['lon'].max() > 180: ds_coarse.coords['lon'] = (ds_coarse['lon'] + 180) % 360 - 180
    ds_fine = ds_fine.sortby('lat').sortby('lon')
    ds_coarse = ds_coarse.sortby('lat').sortby('lon')
    print("标准化时间坐标...")
    if 'step' in ds_fine.dims and 'time' in ds_fine.dims:
        ds_fine_stacked = ds_fine.stack(sample=('time', 'step'))
        valid_time = ds_fine_stacked.time + ds_fine_stacked.step
        ds_fine_flat = ds_fine_stacked.reset_index('sample')
        ds_fine_flat['sample'] = valid_time
        ds_fine = ds_fine_flat.drop_vars(['time', 'step']).rename({'sample': 'time'}).set_index(time='time')
    ds_fine['time'] = pd.to_datetime(ds_fine['time'].values).floor('h')
    ds_coarse['time'] = ds_coarse.time - pd.to_timedelta('30m')
    _, u_idx_f = np.unique(ds_fine['time'], return_index=True); ds_fine = ds_fine.isel(time=u_idx_f)
    _, u_idx_c = np.unique(ds_coarse['time'], return_index=True); ds_coarse = ds_coarse.isel(time=u_idx_c)
    print(f"裁剪区域: LAT {lat_range}, LON {lon_range}")
    ds_fine_cropped = ds_fine.sel(lat=slice(*lat_range), lon=slice(*lon_range))
    ds_coarse_cropped = ds_coarse.sel(lat=slice(*lat_range), lon=slice(*lon_range))
    print("\n步骤 1: 对齐时间坐标...")
    coarse_aligned, fine_aligned = xr.align(ds_coarse_cropped, ds_fine_cropped, join='inner', exclude=['lat', 'lon'])
    print(f"时间对齐成功，找到 {len(fine_aligned.time)} 个共同的小时级时间点。")
    print("\n步骤 2: 空间重采样...")
    coarse_regridded = coarse_aligned.interp_like(fine_aligned, method='linear')
    print("空间重采样完成。")
    return coarse_regridded, fine_aligned

if __name__ == "__main__":
    if not os.path.exists(OUTPUT_DIR):
        print(f"创建输出目录: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR)
    
    coarse_lazy, fine_lazy = prepare_yearly_hourly_data(GRIB_DIR_PATH, NC4_DIR_PATH, LAT_RANGE, LON_RANGE)
    

    coarse_processed = coarse_lazy.transpose('time', 'lat', 'lon')
    fine_processed = fine_lazy.transpose('time', 'lat', 'lon')
    
    final_datasets = {}
    for name, ds in [('coarse', coarse_processed), ('fine', fine_processed)]:
        print(f"--- 开始处理 {name} 数据集 ---")
        
        # 1. 时间插值
        print("  - 规划时间插值...")
        ds_time_interp = ds.chunk({"time": -1, "lat": "auto", "lon": "auto"})
        interpolated_vars = {}
        for var in ds_time_interp.data_vars:
            interpolated_vars[var] = ds_time_interp[var].interpolate_na(dim='time', method='linear', fill_value="extrapolate")
        final_ds = xr.Dataset(interpolated_vars, coords=ds_time_interp.coords)

        # 2. 检查并进行空间插值
        sample_var_name = next(iter(final_ds.data_vars))
        print("  - 检查是否需要空间插值修复...")
        if final_ds[sample_var_name].load().isnull().any():

            print("    重新分块以进行空间插值...")
            final_ds_rechunked = final_ds.chunk({"lon": -1, "lat": -1, "time": "auto"})
            print("    执行空间插值 (lon)...")
            repaired_ds = final_ds_rechunked.interpolate_na(dim='lon', method='nearest', fill_value="extrapolate")
            print("    执行空间插值 (lat)...")
            repaired_ds = repaired_ds.interpolate_na(dim='lat', method='nearest', fill_value="extrapolate")
            final_datasets[name] = repaired_ds
        else:
            print("  - 无需空间修复。")
            final_datasets[name] = final_ds

    print("\n所有插值任务已规划完毕。")

    print("\n正在执行所有计算并加载最终数据到内存... 这可能需要一些时间和内存。")
    fine_final = final_datasets['fine'].load()
    coarse_final = final_datasets['coarse'].load()
    print("数据加载完成！")
    
    if os.path.exists(FINE_OUTPUT_PATH): os.remove(FINE_OUTPUT_PATH)
    if os.path.exists(COARSE_OUTPUT_PATH): os.remove(COARSE_OUTPUT_PATH)
    
    print(f"\n保存处理后的细分辨率数据到: {FINE_OUTPUT_PATH}")
    fine_final.to_netcdf(FINE_OUTPUT_PATH)
    
    print(f"保存重采样后的粗分辨率数据到: {COARSE_OUTPUT_PATH}")
    coarse_final.to_netcdf(COARSE_OUTPUT_PATH)
    
    print("\n 所有处理完毕！数据已准备好。")

