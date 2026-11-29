# alternate C and Python so that heat affects both the same way
sensors() { printf ' temp=%s freq_khz=%s' "$(sort -n /sys/class/thermal/thermal_zone*/temp | tail -1)" "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null)"; }
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null) thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
for round in 1 2 3; do
  for prec in f32 wf16; do
    for who in c0 py-notorch py-torch c150 c1000; do
      sleep 20
      printf 'round=%s prec=%s who=%s ' "$round" "$prec" "$who"
      case $who in
        c0) "$1" "$prec" 0 ;;
        c150) "$1" "$prec" 150 ;;
        c1000) "$1" "$prec" 1000 ;;
        py-notorch) "$2" "$3" "$prec" notorch | tr -d '\n' ;;
        py-torch) "$2" "$3" "$prec" torch | tr -d '\n' ;;
      esac
      sensors; echo
    done
  done
done
