def transform_float_to_string(float_value: float) -> str:
    s = str(float_value)
    s = s.replace('.', 'o')
    if s != '0':
        s = s.strip('0')
    return s