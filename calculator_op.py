import tkinter as tk
import operator

operations = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}

def add_digit(digit):
    current = entry.get()
    entry.delete(0, tk.END)
    entry.insert(0, current + str(digit))

def add_operator(op):
    current = entry.get()
    if current and current[-1] in operations:
        return  # 既に演算子がある場合は何もしない
    entry.delete(0, tk.END)
    entry.insert(0, current + op)

def clear():
    entry.delete(0, tk.END)

# 以下はGUI部分で変更なし
root = tk.Tk()
root.title("電卓")

entry = tk.Entry(root, width=20, borderwidth=5, font=("Arial", 16))
entry.grid(row=0, column=0, columnspan=4, padx=10, pady=10)

buttons = [
    '7', '8', '9', '/',
    '4', '5', '6', '*',
    '1', '2', '3', '-',
    '0', '.', '=', '+'
]

row = 1
col = 0

for button_text in buttons:
    if button_text == '=':
        # calculate関数の呼び出しを削除
        command = lambda: None # 何もしないコマンドを指定
    elif button_text in '+-*/':
        command = lambda op=button_text: add_operator(op)
    elif button_text == 'C':
        command = clear
    else:
        command = lambda num=button_text: add_digit(num)

    button = tk.Button(root, text=button_text, width=5, height=2, font=("Arial", 14), command=command)
    button.grid(row=row, column=col, padx=5, pady=5)

    col += 1
    if col > 3:
        col = 0
        row += 1


clear_button = tk.Button(root, text='C', width=5, height=2, font=("Arial", 14), command=clear)
clear_button.grid(row=row, column=col, padx=5, pady=5)


root.mainloop()