"""测试包。按运行重量分成三组，``python -m unittest discover -s tests`` 一次跑完。

* ``unit/``：纯逻辑，只读本地小数组或构造数据，无子进程、无仿真。
* ``pipeline/``：会起子进程，覆盖启动器、扫描状态机与离线检查链路。
* ``fixtures/``：被上面两组引用的夹具，文件名不以 ``test`` 开头，不会被 discover 收走。
"""
