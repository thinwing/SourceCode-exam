import tkinter as tk
import re

def add_digit(digit):
    current = entry.get()
    entry.delete(0, tk.END)
    entry.insert(0, current + str(digit))

def add_operator(op):
    current = entry.get()
    if current and current[-1] in "+-*/":
        return
    entry.delete(0, tk.END)
    entry.insert(0, current + op)

def clear():
    entry.delete(0, tk.END)


def calculate(): #ここに計算機能のコードを書いていきましょう。
    current = entry.get()
    plus = (re.search('+', current))
    minus = (re.search('-', current))
    kakeru = (re.search('*', current))
    waru = (re.search('/', current))

    
    suuji = re.findall(r'\d+', current)  # 文字列から数字にマッチするものをリストとして取得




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
        command = calculate
    elif button_text in '+-*/':
        def command(op=button_text): return add_operator(op)
    elif button_text == 'C':
        command = clear
    else:
        def command(num=button_text): return add_digit(num)

    button = tk.Button(root, text=button_text, width=5,
    height=2, font=("Arial", 14), command=command)
    button.grid(row=row, column=col, padx=5, pady=5)

    col += 1
    if col > 3:
        col = 0
        row += 1

clear_button = tk.Button(root, text='C', width=5,
height=2, font=("Arial", 14), command=clear)
clear_button.grid(row=row, column=col, padx=5, pady=5)

root.mainloop()
