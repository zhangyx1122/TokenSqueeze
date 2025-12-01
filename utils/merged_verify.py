import signal
import sys
from math_verify import parse, verify

sys.path.append("/root/workspace/long2short_nips")
sys.path.append("/root/workspace/long2short_nips/src")
from utils.math500_verify import is_equiv as is_equiv_math500
from utils.orz_verify import is_equiv as is_equiv_orz
from utils.qwen_verify import math_equal

# 定义超时异常
class TimeoutException(Exception):
    pass

# 定义超时调用函数
def timeout_call(func, timeout_sec, *args, **kwargs):
    def handler(_signum, _frame):
        raise TimeoutException("Timeout reached")
    signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout_sec)
    try:
        return func(*args, **kwargs)
    finally:
        signal.alarm(0)

# 将 parse 和 verify 合并为一个函数
def math_math_verify(gt, pred):
    gt_parsed = parse(gt)
    pred_parsed = parse(pred)
    return verify(gt_parsed, pred_parsed)

def merged_verify(gt, pred, min_cor=1):
    gt, pred = str(gt), str(pred)

    cor_cnt = 0
    
    # orz verify
    try:
        if timeout_call(is_equiv_orz, 1, pred, gt):
            cor_cnt += 1
            if cor_cnt >= min_cor:
                return True
    except TimeoutException:
        pass

    # math500 verify
    try:
        if timeout_call(is_equiv_math500, 1, gt, pred):
            cor_cnt += 1
            if cor_cnt >= min_cor:
                return True
    except TimeoutException:
        pass
    
    # nath_math_verify (整合了 parse 和 verify)
    try:
        if timeout_call(math_math_verify, 1, gt, pred):
            cor_cnt += 1
            if cor_cnt >= min_cor:
                return True
    except TimeoutException:
        pass

    # qwen verify
    try:
        if timeout_call(math_equal, 1, gt, pred):
            cor_cnt += 1
            if cor_cnt >= min_cor:
                return True
    except TimeoutException:
        pass

    return False
